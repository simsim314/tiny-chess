// End-to-end throughput: the search with the GPU network on a few positions, and where the time goes
// (replay and encoding, network, apply and backup, redistribution).
// Usage: bench [nodes per position] [batch] [threads] [checkpoint]
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../src/search.hpp"

int main(int argc, char** argv) {
    const int64_t nodes = argc > 1 ? std::atoll(argv[1]) : 200000;
    hybrid::Params params;
    if (argc > 2) params.batch = std::atoi(argv[2]);
    if (argc > 3) params.threads = std::atoi(argv[3]);
    const std::string checkpoint = argc > 4 ? argv[4]
                                            : "weights/tiny-chess-1305.pt";
    const hybrid::NetWeights weights = hybrid::NetWeights::load(checkpoint);
    auto net = hybrid::make_cuda_evaluator(weights, params.batch, params.batch * 64);
    hybrid::Search search(*net, params);

    const char* positions[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    double seconds = 0;
    int64_t evaluations = 0;
    hybrid::SearchStats total;
    for (const char* fen : positions) {
        search.set_position(chess::Board(fen));
        hybrid::Limits limits;
        limits.nodes = nodes;
        const chess::Move best = search.run(limits);
        const hybrid::SearchStats& s = search.stats();
        const auto lines = search.root_lines();
        std::printf("%-72s %s %+6.0f cp  %8lld evals (%lld probes, %lld expansions, %lld cache) %.2f s = %.0f/s; "
                    "prepare %.2f net %.2f apply %.2f redistribute %.2f (refresh %.2f) s; %lld redistributions, depth %d, "
                    "storage %.0f MB, sigma_q %.2f; %lld batches %lld sweeps, %.0f nodes and %.0f candidates per sweep, live nodes %zu, %lld redistributions %lld full\n",
                    fen, chess::uci::moveToUci(best).c_str(), lines.front().mu * hybrid::CP_PER_LOGIT,
                    static_cast<long long>(s.evaluations()), static_cast<long long>(s.probes),
                    static_cast<long long>(s.expansions), static_cast<long long>(s.cache_hits), s.seconds,
                    s.evaluations() / s.seconds, s.prepare_seconds, s.net_seconds, s.apply_seconds,
                    s.redistribute_seconds, s.refresh_seconds, static_cast<long long>(s.redistributions), s.max_depth,
                    s.peak_storage / 1048576.0, search.sigma_q(), (long long)s.batches, (long long)s.sweeps, double(s.swept_nodes) / s.sweeps, double(s.candidates) / s.sweeps, search.tree().live_nodes(), (long long)s.redistributions, (long long)s.full_refreshes);
        seconds += s.seconds;
        evaluations += s.evaluations();
        total.prepare_seconds += s.prepare_seconds;
        total.net_seconds += s.net_seconds;
        total.apply_seconds += s.apply_seconds;
        total.redistribute_seconds += s.redistribute_seconds;
        total.replay_seconds += s.replay_seconds;
        total.moves_seconds += s.moves_seconds;
        total.encode_seconds += s.encode_seconds;
        total.select_seconds += s.select_seconds;
        total.pack_seconds += s.pack_seconds;
        total.backup_seconds += s.backup_seconds;
        total.collapse_seconds += s.collapse_seconds;
        total.wait_seconds += s.wait_seconds;
        total.gather_seconds += s.gather_seconds;
        total.refresh_seconds += s.refresh_seconds;
    }
    std::printf("total: %lld evaluations in %.2f s = %.0f/s (batch %d, %d threads); prepare %.0f%%, net %.0f%%, "
                "apply %.0f%%, redistribute %.0f%%\n",
                static_cast<long long>(evaluations), seconds, evaluations / seconds, params.batch, params.threads,
                100 * total.prepare_seconds / seconds, 100 * total.net_seconds / seconds,
                100 * total.apply_seconds / seconds, 100 * total.redistribute_seconds / seconds);
    const double prep_wall = total.prepare_seconds - total.pack_seconds;
    const double thread_sum = total.replay_seconds + total.moves_seconds + total.encode_seconds;
    auto pct = [&](double x) { return 100 * x / seconds; };
    std::printf("profile (%% of wall): select %.1f (sweep %.1f) | prepare %.1f [threads: replay %.0f%% moves %.0f%% encode %.0f%% of "
                "%.2f thread-s] | pack %.1f | net %.1f (CPU waits %.1f) | apply %.1f | backup %.1f | redistribute %.1f (refresh %.1f, "
                "collapse %.1f, rest %.1f) | other %.1f\n",
                pct(total.select_seconds), pct(total.gather_seconds), pct(prep_wall), 100 * total.replay_seconds / thread_sum,
                100 * total.moves_seconds / thread_sum, 100 * total.encode_seconds / thread_sum, thread_sum,
                pct(total.pack_seconds), pct(total.net_seconds), pct(total.wait_seconds),
                pct(total.apply_seconds - total.backup_seconds), pct(total.backup_seconds),
                pct(total.redistribute_seconds), pct(total.refresh_seconds), pct(total.collapse_seconds),
                pct(total.redistribute_seconds - total.refresh_seconds - total.collapse_seconds),
                pct(seconds - total.select_seconds - total.prepare_seconds - total.wait_seconds - total.apply_seconds -
                    total.redistribute_seconds));
    return 0;
}
