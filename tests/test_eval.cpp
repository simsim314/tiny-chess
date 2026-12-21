// The search's GPU evaluation (every kernel of eval_phases.cuh, as an expansion) vs the CPU reference
// (engine/eval_ref.h): the value q and the prior of every legal move, on the input positions and all their children.
//   test_eval NET_DIR < tests/ref500.jsonl
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include "../engine/eval_ref.h"
#include "../engine/fen.h"
#include "../engine/search.cuh"

using namespace gc;

int main(int argc, char** argv) {
    static net::Weights w;
    w.load(argc > 1 ? argv[1] : "net");
    const ThreatTable tt = threat_table_init();
    gs::Search search(w, 1500);
    std::vector<Board> boards;
    std::string line;
    while (std::getline(std::cin, line)) {
        const size_t p = line.find("\"fen\": \"");
        if (p == std::string::npos) continue;
        const Board b = parse_fen(line.substr(p + 8, line.find('"', p + 8) - p - 8));
        boards.push_back(b);
        Move ms[MAX_MOVES];
        const int n = gen_legal(b, ms);
        for (int i = 0; i < n; ++i) { Board c = b; make_move(c, ms[i]); boards.push_back(c); }
    }
    const auto out = search.debug_eval(boards);
    double qmax = 0, pmax = 0, psum = 0;
    long nmoves = 0, missing = 0, count_bad = 0, terminal = 0;
    for (size_t i = 0; i < boards.size(); ++i) {
        const Board& b = boards[i];
        Move ms[MAX_MOVES];
        const int n = gen_legal(b, ms);
        if (n == 0) { ++terminal; continue; }               // mate / stalemate: no value to compare
        const ref::Value o = ref::evaluate(w, tt, b);
        const std::vector<float> pr = ref::priors(o, ref::move_scores(w, o, b, ms, n), search.params.policy_temp);
        std::map<Move, float> prior;
        for (int m = 0; m < n; ++m) prior[ms[m]] = pr[m];
        qmax = std::max(qmax, (double)std::abs(o.q - out[i].q));
        if ((int)out[i].moves.size() != n) ++count_bad;
        for (size_t k = 0; k < out[i].moves.size(); ++k) {
            auto it = prior.find(out[i].moves[k]);
            if (it == prior.end()) { ++missing; continue; }
            const double e = std::abs(it->second - out[i].p[k]);
            pmax = std::max(pmax, e); psum += e; ++nmoves;
        }
    }
    printf("%zu positions (%ld without legal moves): |q gpu - cpu| max %.6f; move counts differ %ld; moves missing %ld;"
           " prior |gpu - cpu| mean %.2e max %.2e over %ld moves\n", boards.size(), terminal, qmax, count_bad, missing,
           psum / std::max(1L, nmoves), pmax, nmoves);
    const bool ok = qmax < 1e-5 && !count_bad && !missing && pmax < 1e-4 && nmoves > 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
