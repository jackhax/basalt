#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/ram_load.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <memory>

namespace basalt::prefill {
using namespace detail;

void Prefill::set_ring_peer(core::PeerExperts* peer) {
    impl_->ring_peer = peer != nullptr && peer->valid() ? peer : nullptr;
}

void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device) {
    const bool on = res != nullptr && cache != nullptr && device >= 0;
    impl_->remote_res = on ? res : nullptr;
    impl_->remote_cache = on ? cache : nullptr;
    impl_->remote_dev = on ? device : -1;
}

void Prefill::set_peer_share(bool on) { impl_->peer_share = on; }
int64_t Prefill::peer_routed_rows_max() const { return impl_->pp ? impl_->pp->T_max : 0; }

void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
    if (layer_end < 0 && impl_->g != nullptr) layer_end = impl_->g->n_layers;   // after init: resolved here
    stage_lb_ = layer_begin;
    stage_le_ = layer_end;
    next_ = next;
    if (layer_begin == 0) {   // the first stage reads its tokens, not rows a stage before it left
        hand_in_ = nullptr;
        rows_in_place_ = false;
    }
}

// The peer card's prompt buffers for routed-only chunks of up to `Tp` tokens in groups of `G` rows: the shared
// transport's dimensions, in one place so that the tier's reserve and the allocation count the same bytes.
static PeerShare::Dims share_dims(const core::ModelGeometry& g, int64_t Tp, int64_t G, const MmqPlan& mp) {
    PeerShare::Dims d;
    d.n_embd = g.n_embd;
    d.n_ff = g.n_ff;
    d.group_bytes = peer_down_at(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES;
    d.act_bytes = mmq::q8_bytes(Tp, g.n_embd);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * g.n_expert_used;   // no row cap: only the row tables grow with it
    d.n_expert = (int) g.n_expert;
    d.launch_experts = MMQ_GROUP;
    d.launch_rows = G;
    // one group buffer, as many as its own gathers had: the group's gather follows the last group's products
    d.stage_bufs = 1;
    d.bufs = 2;
    return d;
}

// The rows of a routed-only chunk peer card `dev` computes, for chunks of up to `chunk` tokens. A chunk longer than
// the cap still shares: the peer takes the experts that fit in these rows and the main card the rest. An NVFP4 pack's
// share on a card without FP4 tensor cores stops at kPeerNoFp4Rows, the main card's FP4 path being the faster past it.
static int64_t peer_rows(int64_t chunk, int dev) {
    int major = 0;
    const bool no_fp4 = fp4_pack() && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major < 10;
    return std::min<int64_t>({chunk, no_fp4 ? kPeerNoFp4Rows : kPeerSlowRows, Prefill::kStreamAllMinPeer - 1});
}

// The tokens a routed-only chunk hands the peer. A peer below sm_80 takes the whole chunk (capped where the
// streamed walk takes over); its rows stay at peer_rows, so some experts remain on the main card. Any other peer
// takes as many tokens as rows.
static int64_t peer_tokens(int64_t chunk, int dev) {
    int major = 0, minor = 0;
    const bool have_cc = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
    // a failed query is treated as sm_80+: tokens stay equal to rows
    if (!have_cc) (void) cudaGetLastError();
    if (have_cc && major * 10 + minor < 80)
        return std::min<int64_t>(chunk, Prefill::kStreamAllMinPeer - 1);
    return peer_rows(chunk, dev);
}

Prefill::PeerMemory Prefill::peer_memory(const core::ModelGeometry& g, int64_t chunk, int peer_dev) {
    if (!mmq_plan().any || chunk <= 0) return {};
    const int64_t Tp = peer_tokens(chunk, peer_dev);
    const auto dims = share_dims(g, Tp, peer_rows(chunk, peer_dev), mmq_plan());
    const uint64_t host = PeerShare::host_bytes(dims);
    const uint64_t mappings = core::pin_mapping_bytes(host);
    return {PeerShare::main_bytes(dims) + mappings, PeerShare::peer_bytes(dims) + mappings, host};
}

bool Prefill::set_peer(core::PeerExperts* peer, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // The peer takes the rows of the routed-only chunks (below stream_all_min()) up to kPeerSlowRows tokens
    // (kPeerNoFp4Rows for an NVFP4 pack on a card without FP4 tensor cores): the activations and result rows cross
    // through host staging (cudaMemcpyPeerAsync) and the streamed ring stays off.
    if (!mmq_plan().any) {
        m.pp.reset();
        if (mmq_plan().mx8_any) return true;   // MXFP8 runs on CUDA0, reading peer/RAM blobs via staging
        err = "prefill peer: needs the MMQ prompt path";
        return false;
    }
    // The prompt share's products are the MMQ kernels. A build without the sm_75 image (PEER_TURING off) keeps a Turing
    // peer's experts and decode rows; the main card with the RAM path read a prompt chunk's expert rows.
#if !defined(BASALT_PEER_TURING)
    {
        int major = 0, minor = 0;
        const bool have_cc = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, peer->device()) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, peer->device()) == cudaSuccess;
        // a query that fails is the same as an unsupported card: the share would launch a kernel the card has no image for
        if (!have_cc) (void) cudaGetLastError();
        if (!have_cc || major * 10 + minor < 80) {
            m.pp.reset();
            if (have_cc)
                basalt::log::info("basalt prefill",
                                  "peer GPU %d is sm_%d%d and this build has no sm_75 MMQ image: a prompt chunk's expert rows stay on the main card",
                                  peer->device(), major, minor);
            else
                basalt::log::info("basalt prefill",
                                  "peer GPU %d: compute capability unavailable; a prompt chunk's expert rows stay on the main card",
                                  peer->device());
            return true;
        }
    }
#endif
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->T_max = peer_tokens(m.T_max, peer->device());
    const int64_t rows = peer_rows(m.T_max, peer->device());
    pp->partial = rows < pp->T_max;
    pp->G = rows;   // one expert never has more rows than the chunk has tokens
    pp->cap_rows = rows * K;   // a longer chunk shares the experts that fit; the rest stay on the main card
    int prim = 0;
    cudaGetDevice(&prim);
    pp->dev = peer->device();
    pp->share = std::make_unique<PeerShare>();
    std::string e2;
    const bool ok = pp->share->open(prim, pp->dev, share_dims(*m.g, pp->T_max, pp->G, mmq_plan()), e2);
    size_t fb = 0, tb = 0;
    {
        const core::OnDevice od(pp->dev);
        basalt::core::gpu_mem_info(&fb, &tb);
    }
    if (!ok) {
        cudaGetLastError();
        err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib)";
        return false;
    }
    basalt::log::info("basalt prefill", "peer GPU %d computes up to %lld of its experts' rows of each prompt chunk up to "
                      "%lld tokens, with compact group buffers; %zu MiB left free on it",
                      pp->dev, (long long) rows, (long long) pp->T_max, fb >> 20);
    m.pp = std::move(pp);
    return true;
}

}  // namespace basalt::prefill
