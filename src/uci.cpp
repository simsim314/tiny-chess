// tiny-chess: UCI over stdin/stdout (docs/search.md section 10). The network runs on the GPU; the search
// runs on a worker thread so `stop` is heard while it thinks.
#include <atomic>
#include <cstdio>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

#include "minimax.hpp"
#include "playouts.hpp"
#include "search.hpp"

namespace {

using namespace hybrid;

// The network shipped with the engine: weights/tiny-chess-1305.pt next to the build/ directory of the binary.
std::string default_weights() {
    char path[4096];
    const ssize_t n = readlink("/proc/self/exe", path, sizeof path - 1);
    if (n <= 0) return "weights/tiny-chess-1305.pt";
    std::string exe(path, static_cast<size_t>(n));
    const std::string dir = exe.substr(0, exe.find_last_of('/'));
    return dir + "/../weights/tiny-chess-1305.pt";
}

std::mutex out_mutex;
void say(const std::string& text) {
    std::lock_guard<std::mutex> lock(out_mutex);
    std::fwrite(text.data(), 1, text.size(), stdout);
    if (text.empty() || text.back() != '\n') std::fputc('\n', stdout);
    std::fflush(stdout);
}

struct Option {
    const char* name;
    float* value;
    float low, high;
};

class Engine {
public:
    Engine() : weights_path_(default_weights()) { hash_mb_ = static_cast<int>(params_.storage_bytes >> 20); }
    ~Engine() { wait(); }

    void loop() {
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream in(line);
            std::string command;
            in >> command;
            if (command == "uci") uci();
            else if (command == "isready") { load(); say("readyok"); }
            else if (command == "setoption") setoption(in);
            else if (command == "ucinewgame") { wait(); board_ = chess::Board(); }
            else if (command == "position") position(in);
            else if (command == "go") go(in);
            else if (command == "stop") { stop_ = true; wait(); }
            else if (command == "quit") { stop_ = true; break; }
        }
        stop_ = true;
        wait();
    }

private:
    std::vector<Option> tunables() {
        return {{"PlayoutTemp", &playout_params_.temperature, 0.f, 10.f},
                {"PlayoutAdjudicate", &playout_params_.adjudicate, 0.5f, 1.f},
                {"SigmaQ", &params_.sigma_q, 0.05f, 3.f},     {"Kappa", &params_.kappa, 0.f, 4.f},
                {"ProbeWeight", &params_.probe_weight, 0.f, 1.f}, {"TrendMax", &params_.t_max, 0.f, 2.f},
                {"PiViable", &params_.pi_viable, 0.f, 0.5f},  {"Margin", &params_.margin, 0.f, 0.5f},
                {"Beta", &params_.beta, 0.f, 1.f},            {"ShareMin", &params_.share_min, 0.f, 0.2f},
                {"PiStop", &params_.pi_stop, 0.5f, 1.f},      {"EpochGrowth", &params_.epoch_growth, 0.01f, 4.f},
                {"SigmaVRatio", &params_.sigma_v_ratio, 0.05f, 3.f}, {"Rho", &params_.rho, 0.f, 4.f},
                {"TailSigma", &params_.tail_sigma, 0.1f, 5.f}, {"ExpandCost", &params_.expand_cost, 1.f, 20.f},
                {"SigmaDecay", &params_.sigma_decay, 0.f, 1e9f},
                {"FinalZ", &params_.final_z, 0.f, 4.f},       {"FinalMargin", &params_.final_margin, 0.f, 0.5f},
                {"PiCut", &params_.pi_cut, 0.f, 0.1f},        {"SigmaLearn", &params_.sigma_learn, 0.f, 0.1f}};
    }

    void uci() {
        say("id name tiny-chess\nid author simsim314");
        say("option name Weights type string default " + weights_path_);
        say("option name Hash type spin default " + std::to_string(hash_mb_) + " min 16 max 65536");
        say("option name Batch type spin default " + std::to_string(params_.batch) + " min 64 max 65536");
        say("option name Threads type spin default " + std::to_string(params_.threads) + " min 1 max 256");
        say("option name MultiPV type spin default 1 min 1 max 16");
        say("option name KStore type spin default " + std::to_string(params_.k_store) + " min 1 max 64");
        say("option name Beam type spin default 0 min 0 max 64");
        say("option name MoveOverhead type spin default " + std::to_string(overhead_ms_) + " min 0 max 5000");
        say("option name FinalRule type spin default 0 min 0 max 2");
        say("option name SearchMode type combo default hybrid var hybrid var playouts var policy var minimax");
        say("option name MinimaxDepth type spin default 3 min 1 max 8");
        say("option name Playouts type spin default " + std::to_string(playout_params_.games) + " min 1 max 1000000");
        say("option name PlayoutMaxPlies type spin default " + std::to_string(playout_params_.max_plies) +
            " min 2 max 2000");
        for (const Option& o : tunables()) {
            char text[160];
            std::snprintf(text, sizeof text, "option name %s type string default %g", o.name, *o.value);
            say(text);
        }
        say("uciok");
    }

    void setoption(std::istringstream& in) {
        std::string word, name, value;
        in >> word;  // "name"
        while (in >> word && word != "value") name += (name.empty() ? "" : " ") + word;
        std::getline(in >> std::ws, value);
        wait();
        if (name == "Weights") {
            weights_path_ = value;
            playouts_.reset();
            search_.reset();
            net_.reset();
            weights_.reset();
        } else if (name == "Hash") {
            hash_mb_ = std::stoi(value);
            params_.storage_bytes = static_cast<size_t>(hash_mb_) << 20;
        } else if (name == "Batch") {
            params_.batch = std::stoi(value);
            playouts_.reset();
            search_.reset();
            net_.reset();  // buffers are sized by the batch
        } else if (name == "Threads") {
            params_.threads = std::stoi(value);
        } else if (name == "MultiPV") {
            multipv_ = std::stoi(value);
        } else if (name == "KStore") {
            params_.k_store = std::stoi(value);
        } else if (name == "Beam") {
            params_.beam = std::stoi(value);
        } else if (name == "MoveOverhead") {
            overhead_ms_ = std::stoi(value);
        } else if (name == "FinalRule") {
            params_.final_rule = std::stoi(value);
        } else if (name == "SearchMode") {
            playouts_mode_ = value == "playouts";
            policy_mode_ = value == "policy";
            minimax_mode_ = value == "minimax";
        } else if (name == "MinimaxDepth") {
            minimax_depth_ = std::stoi(value);
        } else if (name == "Playouts") {
            playout_params_.games = std::stoi(value);
        } else if (name == "PlayoutMaxPlies") {
            playout_params_.max_plies = std::stoi(value);
        } else {
            for (const Option& o : tunables())
                if (name == o.name) *o.value = std::min(std::max(std::stof(value), o.low), o.high);
        }
        playout_params_.threads = params_.threads;
        if (search_) search_->params() = params_;
        if (playouts_) playouts_->params() = playout_params_;
    }

    void load() {
        if (search_) return;
        try {
            if (!weights_) weights_ = std::make_unique<NetWeights>(NetWeights::load(weights_path_));
            if (!net_) net_ = make_cuda_evaluator(*weights_, params_.batch, params_.batch * 64);
            search_ = std::make_unique<Search>(*net_, params_);
            playout_params_.threads = params_.threads;
            playouts_ = std::make_unique<Playouts>(*net_, playout_params_);
        } catch (const std::exception& e) {
            say(std::string("info string cannot load the network: ") + e.what());
        }
    }

    void position(std::istringstream& in) {
        wait();
        std::string word;
        in >> word;
        if (word == "startpos") {
            board_ = chess::Board();
            in >> word;  // "moves", if any
        } else if (word == "fen") {
            std::string fen;
            while (in >> word && word != "moves") fen += (fen.empty() ? "" : " ") + word;
            board_ = chess::Board(fen);
        }
        while (in >> word) board_.makeMove(chess::uci::uciToMove(board_, word));
    }

    void go(std::istringstream& in) {
        wait();
        load();
        if (!search_) {
            say("bestmove 0000");
            return;
        }
        Limits limits;
        double time = -1, inc = 0, movetime = -1;
        int moves_to_go = 0;
        const bool white = board_.sideToMove() == chess::Color::WHITE;
        std::string word;
        while (in >> word) {
            if (word == "infinite") limits.infinite = true;
            else if (word == "nodes") in >> limits.nodes;
            else if (word == "movetime") in >> movetime;
            else if (word == "movestogo") in >> moves_to_go;
            else if (word == (white ? "wtime" : "btime")) in >> time;
            else if (word == (white ? "winc" : "binc")) in >> inc;
            else if (word == "wtime" || word == "btime" || word == "winc" || word == "binc" || word == "depth" ||
                     word == "mate")
                in >> word;  // the opponent's clock; depth and mate are not used
        }
        const double overhead = overhead_ms_ / 1000.0;
        if (movetime >= 0) {
            limits.nominal = limits.minimum = limits.maximum = std::max(movetime / 1000.0 - overhead, 0.01);
        } else if (time >= 0) {
            const double left = std::max(time / 1000.0 - overhead, 0.01);
            const double share = left / (moves_to_go > 0 ? moves_to_go + 1 : 30) + 0.75 * inc / 1000.0;
            limits.nominal = std::min(share, left * 0.5);
            limits.minimum = 0.3 * limits.nominal;
            limits.maximum = std::min(3 * limits.nominal, left * 0.3);
        } else if (!limits.infinite && limits.nodes == 0) {
            limits.infinite = true;
        }
        search_->params() = params_;
        search_->set_multipv(multipv_);
        search_->set_position(board_);
        playouts_->params() = playout_params_;
        playouts_->set_position(board_);
        stop_ = false;
        worker_ = std::thread([this, limits] {
            const auto say_info = [](const std::string& text) { say(text); };
            if (minimax_mode_) {
                Minimax minimax(*net_, params_.threads);
                const MinimaxResult r = minimax.run(board_, minimax_depth_);
                say("info depth " + std::to_string(minimax_depth_) + " score cp " +
                    std::to_string(static_cast<int>(std::lround(r.value * CP_PER_LOGIT))) + " nodes " +
                    std::to_string(r.expansions) + " pv " + chess::uci::moveToUci(r.best));
                say(r.best == chess::Move::NO_MOVE ? "bestmove 0000" : "bestmove " + chess::uci::moveToUci(r.best));
                return;
            }
            const chess::Move best = policy_mode_     ? search_->prior_best()
                                     : playouts_mode_ ? playouts_->run(limits, &stop_, say_info)
                                                      : search_->run(limits, &stop_, say_info);
            while (limits.infinite && !stop_) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            say(best == chess::Move::NO_MOVE ? "bestmove 0000" : "bestmove " + chess::uci::moveToUci(best));
        });
    }

    void wait() {
        if (worker_.joinable()) {
            stop_ = true;
            worker_.join();
        }
    }

    Params params_;
    std::string weights_path_;
    int hash_mb_ = 256, multipv_ = 1, overhead_ms_ = 50;
    chess::Board board_;
    std::unique_ptr<NetWeights> weights_;
    std::unique_ptr<Evaluator> net_;
    std::unique_ptr<Search> search_;
    std::unique_ptr<Playouts> playouts_;
    PlayoutParams playout_params_;
    bool playouts_mode_ = false, policy_mode_ = false, minimax_mode_ = false;
    int minimax_depth_ = 3;
    std::thread worker_;
    std::atomic<bool> stop_{false};
};

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    Engine engine;
    engine.loop();
    return 0;
}
