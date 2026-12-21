// Mistral 5 Nano: an oracle_acts dump of llama.cpp's nemochonk graph as a dump of nc_ref taps, so that compare_dirs (which
// compares two tap dumps by name) can put the CPU reference next to llama.cpp. nc_ref names its taps after the graph's
// nodes (nc_ref.hpp): node "X-N" becomes tap "LN.X", a node without a layer number keeps its name. When a node name appears
// more than once at a position (llama.cpp names several nodes alike), the k-th repetition (k >= 1) becomes "LN.X#k"; the
// first keeps the plain name. Only nodes the oracle wrote to a file are converted; F16 / BF16 data become float32, I32 stays.
#pragma once

#include <string>
#include <vector>

namespace rue::ref::nc {

// Writes OUT_DIR (index.tsv, data/, positions.tsv) from ORACLE_DIR for the given positions (empty = all). Returns the
// number of converted nodes.
int oracle_to_taps(const std::string& oracle_dir, const std::string& out_dir, const std::vector<int>& positions = {});

// Does DIR hold an oracle_acts dump of a nemochonk graph (a node "l_out-0" with 3 streams)?
bool is_nc_oracle_dump(const std::string& dir);

}  // namespace rue::ref::nc
