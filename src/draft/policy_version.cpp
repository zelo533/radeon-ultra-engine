// Anchor translation unit of the policy part of rue_draft (keeps the library non-empty while the real sources grow).
#include "draft/policy_version.hpp"

namespace rue::draft {
const char* policy_version() { return "rue-policy 1"; }
}  // namespace rue::draft
