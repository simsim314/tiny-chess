// sfgpu: the UCI engine around the GPU search.
//   sfgpu [NET_DIR]                         UCI on stdin / stdout
//   sfgpu bench NODES [NET_DIR] < fens      one search per FEN line; prints speed and the PV
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "fen.h"
#include "net.h"
#include "search.cuh"

using namespace gc;

#ifndef DEFAULT_NET
#define DEFAULT_NET "net"
#endif

// q in [-1, 1] to centipawns for GUIs (an arbitrary but monotone scale)
static int to_cp(float q) {
    q = std::max(-0.999f, std::min(0.999f, q));
    return (int)std::lround(90.0 * std::tan(1.5637541897 * q));
}

struct Engine {
    const net::Weights* w = nullptr;
    std::unique_ptr<gs::Search> search;   // built on first need, so that GpuMB can be set first
    gs::Params params;
    int gpu_mb = 0;
    double overhead = 0.03;               // seconds kept back per move (MoveOverhead)
    Board root;
    std::vector<uint64_t> history;        // keys of the game positions before the root
    std::thread worker;

    void ensure() {
        if (search) return;
        search = std::make_unique<gs::Search>(*w, gpu_mb);
        search->params = params;
    }

    void set_position(std::istringstream& is) {
        std::string tok, fen;
        is >> tok;
        if (tok == "startpos") {
            fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
            is >> tok;
        } else {
            while (is >> tok && tok != "moves") fen += tok + " ";
        }
        root = parse_fen(fen);
        history.clear();
        if (tok == "moves")
            while (is >> tok) {
                Move m;
                if (!parse_move(root, tok, &m)) { fprintf(stderr, "illegal move %s\n", tok.c_str()); break; }
                history.push_back(root.key);
                make_move(root, m);
            }
    }

    static void info_cb(const gs::Result& r, void*) {
        printf("info nodes %ld time %d nps %ld\n", r.visits, (int)(r.seconds * 1000),
               (long)(r.visits / std::max(1e-3, r.seconds)));
        fflush(stdout);
    }

    void go(std::istringstream& is) {
        gs::Limits lim;
        std::string tok;
        double wtime = -1, btime = -1, winc = 0, binc = 0, movetime = 0;
        int movestogo = 0;
        bool infinite = false;
        while (is >> tok) {
            if (tok == "wtime") is >> wtime; else if (tok == "btime") is >> btime;
            else if (tok == "winc") is >> winc; else if (tok == "binc") is >> binc;
            else if (tok == "movetime") is >> movetime; else if (tok == "nodes") is >> lim.nodes;
            else if (tok == "movestogo") is >> movestogo; else if (tok == "infinite") infinite = true;
        }
        // time: a fixed movetime, or a share of the clock (1/30 of it plus 3/4 of the increment, at most half)
        if (movetime > 0) lim.seconds = std::max(0.01, movetime / 1000.0 - overhead);
        else if (!infinite && (wtime >= 0 || btime >= 0)) {
            const double t = root.stm == WHITE ? wtime : btime, inc = root.stm == WHITE ? winc : binc;
            const int mtg = movestogo > 0 ? movestogo : 30;
            lim.seconds = std::max(0.02, std::min(t * 0.5, t / mtg + inc * 0.75) / 1000.0 - overhead);
        }
        if (worker.joinable()) worker.join();
        ensure();
        worker = std::thread([this, lim] {
            const gs::Result r = search->run(root, history, lim, info_cb, nullptr);
            std::string pv;
            for (Move m : r.pv) pv += " " + to_uci(m);
            printf("info depth %zu nodes %ld time %d nps %ld score cp %d pv%s\n", r.pv.size(), r.visits,
                   (int)(r.seconds * 1000), (long)(r.visits / std::max(1e-3, r.seconds)), to_cp(r.q), pv.c_str());
            printf("bestmove %s\n", r.best ? to_uci(r.best).c_str() : "0000");
            fflush(stdout);
        });
    }

    void setoption(std::istringstream& is) {
        std::string tok, name, value;
        is >> tok;                                        // "name"
        while (is >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok;
        is >> value;
        gs::Params& p = params;
        try {
            if (name == "GpuMB") { if (!search) gpu_mb = std::stoi(value); }
            else if (name == "MoveOverhead") overhead = std::stoi(value) / 1000.0;
            else if (name == "Cpuct") p.cpuct = std::stof(value);
            else if (name == "CpuctBase") p.cpuct_base = std::stof(value);
            else if (name == "CpuctFactor") p.cpuct_factor = std::stof(value);
            else if (name == "Fpu") p.fpu = std::stof(value);
            else if (name == "PolicyTemp") p.policy_temp = std::stof(value);
            else if (name == "ExpandVisits") p.expand_visits = std::stoi(value);
            else if (name == "WaveMax") p.wave_max = std::stoi(value);
            else if (name == "WaveDiv") p.wave_div = std::stoi(value);
            else if (name == "WaveMin") p.wave_min = std::stoi(value);
        } catch (...) {}
        if (search) search->params = params;
    }
};

static int bench(Engine& e, long nodes) {
    e.ensure();
    std::string line;
    long total_visits = 0, check_bad = -1, check_total = 0;
    double total_seconds = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const size_t p = line.find("\"fen\": \"");                 // a FEN per line, or JSON lines with "fen"
        const std::string fen = p != std::string::npos ? line.substr(p + 8, line.find('"', p + 8) - p - 8) : line;
        gs::Limits lim;
        lim.nodes = nodes;
        const gs::Result r = e.search->run(parse_fen(fen), {}, lim);
        total_visits += r.visits; total_seconds += r.seconds;
        if (r.check_bad >= 0) { check_bad = std::max(check_bad, 0L) + r.check_bad; check_total += r.check_total; }
        std::string pv;
        for (Move m : r.pv) pv += " " + to_uci(m);
        printf("%-60s %8ld visits %6.3f s %7.0f k/s q %+.3f evals %ld exp %ld inc %ld full %ld big %ld lost %ld "
               "waves %ld pv%s\n", fen.c_str(), r.visits, r.seconds, r.visits / r.seconds / 1e3, r.q, r.evals,
               r.expansions, r.incremental, r.full, r.big, r.lost, r.waves, pv.c_str());
        fflush(stdout);
    }
    printf("total %ld visits in %.2f s: %.0f k visits/s\n", total_visits, total_seconds, total_visits / total_seconds / 1e3);
    if (check_bad >= 0) {
        printf("check: incremental accumulators differing from a full rebuild: %ld of %ld  %s\n", check_bad,
               check_total, check_bad == 0 ? "PASS" : "FAIL");
        return check_bad == 0 ? 0 : 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    const bool is_bench = argc > 2 && std::string(argv[1]) == "bench";
    const std::string net_dir = is_bench ? (argc > 3 ? argv[3] : DEFAULT_NET) : (argc > 1 ? argv[1] : DEFAULT_NET);
    static net::Weights w;
    w.load(net_dir);
    Engine e;
    e.w = &w;
    if (is_bench) return bench(e, atol(argv[2]));
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "uci") {
            const gs::Params d;
            printf("id name sfgpu 1.0\nid author Michael Simkin with Claude\n");
            printf("option name GpuMB type spin default 0 min 0 max 65536\n");
            printf("option name MoveOverhead type spin default 30 min 0 max 5000\n");
            printf("option name Cpuct type string default %g\n", d.cpuct);
            printf("option name CpuctBase type string default %g\n", d.cpuct_base);
            printf("option name CpuctFactor type string default %g\n", d.cpuct_factor);
            printf("option name Fpu type string default %g\n", d.fpu);
            printf("option name PolicyTemp type string default %g\n", d.policy_temp);
            printf("option name ExpandVisits type spin default %d min 0 max 100\n", d.expand_visits);
            printf("option name WaveMax type spin default %d min 1 max 16384\n", d.wave_max);
            printf("option name WaveDiv type spin default %d min 1 max 100000\n", d.wave_div);
            printf("option name WaveMin type spin default %d min 1 max 8192\n", d.wave_min);
            // accepted and ignored, so that GUIs and match runners that always send them work
            printf("option name Threads type spin default 1 min 1 max 512\n");
            printf("option name Hash type spin default 256 min 1 max 65536\n");
            printf("uciok\n");
        } else if (cmd == "isready") { e.ensure(); printf("readyok\n"); }
        else if (cmd == "ucinewgame") {}
        else if (cmd == "position") e.set_position(is);
        else if (cmd == "go") e.go(is);
        else if (cmd == "stop") { if (e.search) e.search->stop(); if (e.worker.joinable()) e.worker.join(); }
        else if (cmd == "setoption") e.setoption(is);
        else if (cmd == "quit") { if (e.search) e.search->stop(); break; }
        fflush(stdout);
    }
    if (e.worker.joinable()) e.worker.join();
    return 0;
}
