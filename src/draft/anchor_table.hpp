// The table of the drafter's proposals at EVERY anchor of one generated text (rue-anatomy-sim, rue-policy-sweep): the file the engine writes with RUE_ANATOMY_SHADOW=1 (PREFIX.N.anchors.tsv)
// and rue-policy-sweep --convert writes from a recorded capture. The text is fixed (greedy, or a fixed seed) and a DFlash2 proposal is a function of the committed text alone, so the table
// holds what every possible round would have been offered.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace rue::draft {

struct Anchor {
  uint32_t pos = 0;
  int n = 0;
  int32_t tok[7] = {};
  float conf[7] = {};
  // optional columns (tables converted from a capture; 0 / -1 when absent): the target's top-1 minus top-2 logit at the row before the anchor (the row whose token the anchor is), the length
  // of the copy drafter's match at the anchor and its first seven proposed tokens (-1 = none)
  float margin_prev = 0;
  int copy_len = 0;
  int32_t copy_tok[7] = {-1, -1, -1, -1, -1, -1, -1};
};

struct Table {
  uint32_t prompt_len = 0;
  int think_open = -1, think_close = -1, regime0 = 1;
  uint32_t first_pos = 0;                 // position of text[0]
  std::vector<int32_t> text;              // content[first_pos ..]
  std::vector<Anchor> anchors;            // by position - first_pos (positions are consecutive from the first)
  std::vector<int> have;                  // anchor present
  int L(size_t idx) const {               // proposals (of 7) that equal the text after the anchor
    const Anchor& a = anchors[idx];
    int l = 0;
    while (l < a.n && idx + 1 + static_cast<size_t>(l) < text.size() && a.tok[l] == text[idx + 1 + static_cast<size_t>(l)]) ++l;
    return l;
  }
};

inline bool load_anchor_table(const std::string& fn, Table& t) {
  std::ifstream f(fn);
  if (!f) return false;
  std::string line;
  std::map<uint32_t, Anchor> m;
  int col_mg = -1, col_cl = -1, col_cp[7] = {-1, -1, -1, -1, -1, -1, -1};
  while (std::getline(f, line)) {
    if (line.rfind("# prompt_len", 0) == 0) {
      size_t cl = 0;
      std::sscanf(line.c_str(), "# prompt_len %u content_len %zu think_open %d think_close %d regime0 %d", &t.prompt_len, &cl, &t.think_open, &t.think_close, &t.regime0);
    } else if (line.rfind("# text", 0) == 0) {
      std::istringstream is(line.substr(6));
      long v;
      while (is >> v) t.text.push_back(static_cast<int32_t>(v));
    } else if (line.rfind("pos", 0) == 0) {   // header: the optional columns are found by name
      std::istringstream is(line);
      std::string name;
      for (int i = 0; is >> name; ++i) {
        if (name == "mg") col_mg = i;
        else if (name == "cl") col_cl = i;
        else if (name.size() == 3 && name.compare(0, 2, "cp") == 0 && name[2] >= '1' && name[2] <= '7') col_cp[name[2] - '1'] = i;
      }
    } else if (line.empty() || line[0] == '#') {
      continue;
    } else {
      std::istringstream is(line);
      Anchor a;
      is >> a.pos >> a.n;
      for (int j = 0; j < 7; ++j) is >> a.tok[j];
      for (int j = 0; j < 7; ++j) is >> a.conf[j];
      a.n = std::min(a.n, 7);
      if (col_mg >= 0 || col_cl >= 0 || col_cp[0] >= 0) {
        std::istringstream is2(line);
        std::string v;
        for (int i = 0; is2 >> v; ++i) {
          if (i == col_mg) a.margin_prev = static_cast<float>(std::atof(v.c_str()));
          else if (i == col_cl) a.copy_len = std::atoi(v.c_str());
          else
            for (int j = 0; j < 7; ++j)
              if (i == col_cp[j]) a.copy_tok[j] = std::atoi(v.c_str());
        }
      }
      m[a.pos] = a;
    }
  }
  if (m.empty() || t.text.empty()) return false;
  t.first_pos = t.prompt_len - 1;
  const uint32_t last = m.rbegin()->first;
  t.anchors.assign(last - t.first_pos + 1, Anchor{});
  t.have.assign(t.anchors.size(), 0);
  for (auto& kv : m) {
    if (kv.first < t.first_pos) continue;
    t.anchors[kv.first - t.first_pos] = kv.second;
    t.have[kv.first - t.first_pos] = 1;
  }
  return true;
}

}  // namespace rue::draft
