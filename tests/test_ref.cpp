// The CPU reference (engine/eval_ref.h) vs the trainer's own forward pass in PyTorch (tests/ref500.jsonl, written
// by training/dump_ref.py): violent flag, head index, value, stack activations, every move's features and d.
//   test_ref NET_DIR < tests/ref500.jsonl
#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include "../engine/eval_ref.h"
#include "../engine/fen.h"

using namespace gc;

// minimal parsing of the dump's fixed layout
static std::string field(const std::string& s, const std::string& key) {
    size_t p = s.find("\"" + key + "\": ");
    if (p == std::string::npos) return "";
    p += key.size() + 4;
    if (s[p] == '"') return s.substr(p + 1, s.find('"', p + 1) - p - 1);
    int depth = 0;
    size_t q = p;
    for (; q < s.size(); ++q) {
        if (s[q] == '[') ++depth;
        else if (s[q] == ']') { if (--depth == 0) { ++q; break; } }
        else if (depth == 0 && (s[q] == ',' || s[q] == '}')) break;
    }
    return s.substr(p, q - p);
}
static std::vector<double> numbers(const std::string& s) {
    std::vector<double> out;
    std::string t;
    for (char ch : s) {
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '.' || ch == 'e' || ch == '+') t += ch;
        else if (!t.empty()) { out.push_back(std::stod(t)); t.clear(); }
    }
    if (!t.empty()) out.push_back(std::stod(t));
    return out;
}

int main(int argc, char** argv) {
    static net::Weights w;
    w.load(argc > 1 ? argv[1] : "net");
    const ThreatTable tt = threat_table_init();
    std::string line;
    int npos = 0, vio_bad = 0, head_bad = 0, move_missing = 0, feat_bad = 0, nmoves = 0, c_bad = 0;
    double dv_max = 0, dv_sum = 0, dd_max = 0, dd_sum = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const Board b = parse_fen(field(line, "fen"));
        const ref::Value o = ref::evaluate(w, tt, b);
        if (o.violent != (bool)std::stoi(field(line, "violent"))) ++vio_bad;
        if (o.bucket + 8 * (int)o.violent != std::stoi(field(line, "head"))) ++head_bad;
        const double pv = std::stod(field(line, "v"));
        dv_max = std::max(dv_max, std::abs(o.v - pv));
        dv_sum += std::abs(o.v - pv);
        const auto c = numbers(field(line, "c"));
        for (int i = 0; i < 128; ++i) c_bad += std::abs(c[i] - o.cat[i]) > 1;
        // the trainer's moves, keyed by (from, to, promotion) relative to the side to move
        const auto nums = numbers(field(line, "moves"));
        std::map<std::tuple<int, int, int>, std::vector<double>> pm;
        for (size_t k = 0; k + 7 <= nums.size(); k += 7)
            pm[{(int)nums[k], (int)nums[k + 1], (int)nums[k + 2]}] = {nums[k + 3], nums[k + 4], nums[k + 5], nums[k + 6]};
        Move ms[MAX_MOVES];
        const int n = gen_legal(b, ms);
        const std::vector<float> d = ref::move_scores(w, o, b, ms, n);
        int seen = 0;
        for (int m = 0; m < n; ++m) {
            const MoveFeat f = move_feat(b, ms[m]);
            auto it = pm.find({f.frm, f.to, f.promo});
            if (it == pm.end()) { ++move_missing; continue; }
            ++seen;
            const auto& x = it->second;
            if (x[0] != f.piece || x[1] != f.cap || x[2] != f.cvio) ++feat_bad;
            dd_max = std::max(dd_max, std::abs(d[m] - x[3]));
            dd_sum += std::abs(d[m] - x[3]);
            ++nmoves;
        }
        move_missing += (int)pm.size() - seen;
        ++npos;
    }
    printf("positions %d: violent mismatches %d, head mismatches %d, stack activations off by > 1: %d\n", npos,
           vio_bad, head_bad, c_bad);
    printf("value |cpu - pytorch|: mean %.3f max %.3f (internal units; the trainer works in float)\n",
           dv_sum / std::max(1, npos), dv_max);
    printf("moves %d: missing %d, feature mismatches %d, d |cpu - pytorch| mean %.4f max %.4f\n", nmoves,
           move_missing, feat_bad, dd_sum / std::max(1, nmoves), dd_max);
    const bool ok = npos > 0 && !vio_bad && !head_bad && !move_missing && !feat_bad && dv_max <= 2.0 && dd_max < 0.01;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
