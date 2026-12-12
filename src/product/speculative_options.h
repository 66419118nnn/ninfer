#pragma once

#include "ninfer/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (value == "dspark") { return SpeculativeBackend::DSpark; }
    if (value == "dmtp") { return SpeculativeBackend::Dmtp; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    case SpeculativeBackend::DSpark:
        return "dspark";
    case SpeculativeBackend::Dmtp:
        return "dmtp";
    }
    return "unknown";
}

[[nodiscard]] inline SpeculativeLengthPolicy
parse_speculative_length_policy(std::string_view value) {
    if (value == "adaptive") return SpeculativeLengthPolicy::Adaptive;
    if (value == "fixed") return SpeculativeLengthPolicy::Fixed;
    throw std::invalid_argument("invalid speculative length policy: " + std::string(value));
}

[[nodiscard]] inline const char*
speculative_length_policy_name(SpeculativeLengthPolicy policy) noexcept {
    switch (policy) {
    case SpeculativeLengthPolicy::Adaptive:
        return "adaptive";
    case SpeculativeLengthPolicy::Fixed:
        return "fixed";
    }
    return "unknown";
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("nonzero drafts or an optimized proposal head require an "
                                        "enabled speculative backend");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.draft_tokens == 0 || options.draft_tokens > 5) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,5]");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash2:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DSpark:
        if (options.draft_tokens == 0 || options.draft_tokens > 7) {
            throw std::invalid_argument("--spec dspark requires --draft-tokens in [1,7]");
        }
        return;
    case SpeculativeBackend::Dmtp:
        if (options.draft_tokens == 0 || options.draft_tokens > 7) {
            throw std::invalid_argument("--spec dmtp requires --draft-tokens in [1,7]");
        }
        if (options.dmtp_path.empty()) {
            throw std::invalid_argument("--spec dmtp requires --dmtp-path");
        }
        if (!(options.dmtp_early_exit_tau >= 0.0F && options.dmtp_early_exit_tau <= 1.0F)) {
            throw std::invalid_argument("--dmtp-early-exit-tau must be in [0,1]");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace ninfer::product
