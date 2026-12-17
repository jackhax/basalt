// src/core/expert_tier_no_turing.cpp - expert_tier.cpp compiled as a build without the sm_75 MMQ image, so
// expert_tier_no_turing_test links the prompt-share refusal a -DPEER_TURING=OFF build has. The static library's own copy
// of this file is dropped from the archive the test links.
#if defined(BASALT_PEER_TURING)
#undef BASALT_PEER_TURING
#endif
#include "expert_tier.cpp"
