/*
  Lazy PUCT search for networks whose move values cost more than the position value (the tiny-chess network:
  the value alone is the trunk, ~56K multiply-adds; an expansion adds every legal move's value and policy,
  ~4.8K per move, ~210K for 32 moves).

  The search is lc0's PUCT (cpuct with its growth term, relative first-play urgency, value averaging, the most
  visited root move), with two differences:
    1. Lazy expansion. A node's first visit asks only for its value. It is expanded (policy and move values) when
       a later visit reaches it; that visit stops there. Most nodes are visited once (65% at 20k visits), so most
       expansions are saved.
    2. Optional use of the move values the parent's expansion already returned: as the placeholder value of
       unvisited moves (SeedWeight), and in the value an expansion backs up (ExpandMix: the best move value
       mixed with the position value, a one-ply search).
  Defaults (tuned on 1000 holdout positions at 1 GMAC per move, re-checked at ~1.7M visits): expand on the fifth
  visit, cpuct 2.3, cpuct factor 5.88, FPU reduction 0.9, batches of 64 visits, with the backend's policy_temp=0.84.
  Threads: 6 by default, on one shared tree without a lock (atomic visit counts and virtual losses on the edges, nodes
  claimed by one thread while they wait for the network, fixed arenas that never move). While some threads wait for
  the GPU the others descend and build positions; that overlap is the reason for more threads than the 3 that the
  CPU work alone would keep busy.
  The budget can be counted in multiply-adds (LazyMacBudget): every evaluation adds its cost, cache hits add none.
  Info lines report "macs", "values" and "expansions".
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>

#include "chess/gamestate.h"
#include "chess/position.h"
#include "chess/uciloop.h"
#include "neural/backend.h"
#include "search/register.h"
#include "search/search.h"
#include "utils/exception.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace {

using Clock = std::chrono::steady_clock;
double Since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Multiply-adds of one tiny-chess evaluation: the trunk (gate, three experts, value head), the board side of the
// move taps, and per move its taps and read-out.
// A value-only board shares the batch's single network call, so it also runs the board taps (+3840).
constexpr double kTrunkMacs = 56000, kTapMacs = 3840, kMoveMacs = 4800, kValueMacs = kTrunkMacs + kTapMacs;
double ExpandMacs(size_t moves) { return kTrunkMacs + kTapMacs + kMoveMacs * moves; }

const OptionId kLazyId{"lazy-expand", "LazyExpand", "First visits ask only for the value; expand on a revisit."};
const OptionId kExpandVisitsId{"lazy-expand-visits", "LazyExpandVisits",
                               "Visits a node needs before a visit expands it (1: expand on the second visit)."};
const OptionId kCpuctId{"lazy-cpuct", "LazyCpuct", "cpuct_init."};
const OptionId kCpuctBaseId{"lazy-cpuct-base", "LazyCpuctBase", "cpuct_base."};
const OptionId kCpuctFactorId{"lazy-cpuct-factor", "LazyCpuctFactor", "cpuct_factor."};
const OptionId kFpuId{"lazy-fpu", "LazyFpu", "Relative first play urgency reduction."};
const OptionId kSeedWeightId{"lazy-seed-weight", "LazySeedWeight",
                             "Weight of the parent's network value of an unvisited move in its placeholder value."};
const OptionId kSeedReductionId{"lazy-seed-reduction", "LazySeedReduction",
                                "Subtracted from that move value before use."};
const OptionId kExpandMixId{"lazy-expand-mix", "LazyExpandMix",
                            "Weight of the best move value in the value an expansion backs up."};
const OptionId kMacBudgetId{"lazy-mac-budget", "LazyMacBudget",
                            "Stop after this many million multiply-adds (0: no limit)."};
const OptionId kBatchId{"lazy-batch", "LazyBatch", "Visits gathered per network batch."};
const OptionId kThreadsId{"lazy-threads", "LazyThreads",
                          "Search threads. Each gathers its own batch on the shared tree; building positions, "
                          "encoding and the network call run in parallel with the others."};
const OptionId kLockId{"lazy-lock", "LazyLock",
                        "Gather and apply each batch under one tree lock (the old scheduling: a batch is picked on a "
                        "tree no other thread changes meanwhile); off: threads descend concurrently."};
const OptionId kOwnerId{"lazy-owner", "LazyOwner",
                         "One thread owns the tree: it alone descends and applies results, batch after batch, as under "
                         "the tree lock, while helper threads build the positions and run the network. LazyThreads is "
                         "then the number of batches in flight (and of helpers). Off: every thread searches the shared "
                         "tree (LazyLock decides whether with a lock)."};
const OptionId kTraversersId{"lazy-traversers", "LazyTraversers",
                              "With LazyOwner: this many threads descend the tree concurrently (virtual loss and leaf "
                              "claims are theirs), build the positions and run the network, and send every result and "
                              "backup to the owner thread, the only one that writes values and visits. 0: the owner "
                              "descends alone."};
const OptionId kPipelineId{"lazy-pipeline", "LazyPipeline",
                            "With LazyTraversers: batches each traversal thread keeps in flight. 2: it gathers and "
                            "builds the next batch while its previous one is on the GPU (a GPU thread of its own "
                            "runs the network) and waits for the owner only when all of them are out."};
const OptionId kLinksId{"lazy-links", "LazyLinks",
                         "A visit that reaches a leaf already waiting for the network links to it instead of turning "
                         "back (a collision): it keeps its virtual loss and is backed up with the leaf's result, as a "
                         "re-visit of that leaf. Off: the visit is undone and ends the batch (LazyMaxCollisions)."};
const OptionId kBatchDescentId{"lazy-batch-descent", "LazyBatchDescent",
                               "With LazyTraversers and LazyLinks: a traversal thread sends its whole batch down the "
                               "tree at once. Each node shares its visits among its children by the same picks the "
                               "visits would make one after another (virtual loss included), reading the node's "
                               "statistics once instead of once per visit."};
const OptionId kProfileId{"lazy-profile", "LazyProfile",
                           "Time the parts of building a request (replay, game-over check, move generation, "
                           "encoding) and report them in the info line (prof_*_ms, summed over threads)."};
const OptionId kStoredBoardsId{"lazy-stored-boards", "LazyStoredBoards",
                                "With LazyTraversers: an expanded node keeps its position, and a request builds its "
                                "own as the parent's position plus one move (repetitions checked against the stored "
                                "positions on the path and the game), instead of replaying the moves from the root."};
const OptionId kStreamId{"lazy-stream", "LazyStream",
                          "With LazyOverlap and one batch per traversal thread: while the batch is still being "
                          "descended, every this many network inputs are sent to the GPU at once (0: the whole batch "
                          "after the descent). The search is unchanged; the GPU starts on the batch earlier. Needs "
                          "TINY_STREAMS >= 4 x LazyTraversers."};
const OptionId kSelfApplyId{"lazy-self-apply", "LazySelfApply",
                             "With LazyOverlap: no owner hand-off. Each traversal thread launches a batch, waits for "
                             "its previous batch (computed meanwhile), applies it itself under a short lock, then "
                             "descends and builds the next batch while the GPU computes. A batch is descended with "
                             "only the thread's batch on the GPU missing from the tree."};
const OptionId kOverlapId{"lazy-overlap", "LazyOverlap",
                           "With LazyStoredBoards: a batch goes to the GPU first and its game-over checks run while "
                           "the GPU computes (with LazyPipeline 2, the traversal thread then gathers its next batch)."};
const OptionId kMaxCollisionsId{"lazy-max-collisions", "LazyMaxCollisions",
                                "Collisions (visits reaching a node already waiting for the network) a batch may "
                                "skip before it is sent; 0: send at the first collision."};

struct Params {
  bool lazy, lock, owner, links, batch_descent, profile, stored_boards, overlap, self_apply;
  int expand_visits, batch, max_collisions, threads, traversers, pipeline, stream;
  float cpuct, cpuct_base, cpuct_factor, fpu, seed_weight, seed_reduction, expand_mix;
  double mac_budget;
  explicit Params(const OptionsDict& o)
      : lazy(o.Get<bool>(kLazyId)),
        lock(o.Get<bool>(kLockId)),
        owner(o.Get<bool>(kOwnerId)),
        links(o.Get<bool>(kLinksId)),
        batch_descent(o.Get<bool>(kBatchDescentId)),
        profile(o.Get<bool>(kProfileId)),
        stored_boards(o.Get<bool>(kStoredBoardsId)),
        overlap(o.Get<bool>(kOverlapId)),
        self_apply(o.Get<bool>(kSelfApplyId)),
        expand_visits(o.Get<int>(kExpandVisitsId)),
        batch(o.Get<int>(kBatchId)),
        max_collisions(o.Get<int>(kMaxCollisionsId)),
        threads(o.Get<int>(kThreadsId)),
        traversers(o.Get<int>(kTraversersId)),
        pipeline(o.Get<int>(kPipelineId)),
        stream(o.Get<int>(kStreamId)),
        cpuct(o.Get<float>(kCpuctId)),
        cpuct_base(o.Get<float>(kCpuctBaseId)),
        cpuct_factor(o.Get<float>(kCpuctFactorId)),
        fpu(o.Get<float>(kFpuId)),
        seed_weight(o.Get<float>(kSeedWeightId)),
        seed_reduction(o.Get<float>(kSeedReductionId)),
        expand_mix(o.Get<float>(kExpandMixId)),
        mac_budget(o.Get<float>(kMacBudgetId) * 1e6) {}
};

void Populate(OptionsParser* options) {
  options->Add<BoolOption>(kLazyId) = true;
  options->Add<BoolOption>(kLockId) = false;
  options->Add<BoolOption>(kOwnerId) = true;
  options->Add<BoolOption>(kLinksId) = false;
  options->Add<BoolOption>(kBatchDescentId) = false;
  options->Add<BoolOption>(kProfileId) = false;
  options->Add<BoolOption>(kStoredBoardsId) = false;
  options->Add<BoolOption>(kOverlapId) = false;
  options->Add<BoolOption>(kSelfApplyId) = false;
  options->Add<IntOption>(kExpandVisitsId, 1, 1000) = 4;
  options->Add<FloatOption>(kCpuctId, 0.f, 100.f) = 2.3f;
  options->Add<FloatOption>(kCpuctBaseId, 1.f, 1e9f) = 38739.f;
  options->Add<FloatOption>(kCpuctFactorId, 0.f, 100.f) = 5.88f;
  options->Add<FloatOption>(kFpuId, -10.f, 10.f) = 0.9f;
  options->Add<FloatOption>(kSeedWeightId, 0.f, 1.f) = 0.f;
  options->Add<FloatOption>(kSeedReductionId, -2.f, 2.f) = 0.f;
  options->Add<FloatOption>(kExpandMixId, 0.f, 1.f) = 0.f;
  options->Add<FloatOption>(kMacBudgetId, 0.f, 1e9f) = 0.f;
  options->Add<IntOption>(kBatchId, 1, 1024) = 64;
  options->Add<IntOption>(kMaxCollisionsId, 0, 100000) = 0;
  options->Add<IntOption>(kThreadsId, 1, 64) = 3;
  options->Add<IntOption>(kTraversersId, 0, 64) = 0;
  options->Add<IntOption>(kPipelineId, 1, 8) = 1;
  options->Add<IntOption>(kStreamId, 0, 1024) = 0;
}

// Repetitions inside the search count as draws; decisive results mean the side to move is mated.
// As PositionHistory::ComputeGameResult, but it stops at the first legal move instead of generating them all.
bool Terminal(const Position& last, float* value) {
  if (last.GetRepetitions() >= 1) {
    *value = 0.f;
    return true;
  }
  const ChessBoard& board = last.GetBoard();
  const KingAttackInfo king_attack_info = board.GenerateKingAttackInfo();
  bool any = false;
  for (const Move m : board.GeneratePseudolegalMoves()) {
    if (board.IsLegalMove(m, king_attack_info)) {
      any = true;
      break;
    }
  }
  if (!any) {
    *value = board.IsUnderCheck() ? -1.f : 0.f;
    return true;
  }
  if (!board.HasMatingMaterial() || last.GetRule50Ply() >= 100) {
    *value = 0.f;
    return true;
  }
  return false;
}
bool Terminal(const PositionHistory& h, float* value) { return Terminal(h.Last(), value); }

// ---- the tree ---------------------------------------------------------------------------------------------
// Shared by the search threads without a lock: visit counts, virtual losses and value sums are atomics, a node's
// expansion is published by its state (release), a child is created by the thread that wins its edge, and a node
// waiting for the network is claimed by one thread (`claim`). Nodes and edges live in fixed arenas that never
// move (reserved address space; untouched pages cost no memory).

// A fixed-capacity array in reserved address space; elements are constructed when allocated.
template <typename T>
class Arena {
 public:
  explicit Arena(size_t capacity) : capacity_(capacity) {
    void* p = mmap(nullptr, capacity * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                   -1, 0);
    if (p == MAP_FAILED) throw Exception("lazy search: cannot reserve the tree");
    data_ = static_cast<T*>(p);
  }
  ~Arena() { munmap(data_, capacity_ * sizeof(T)); }
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  T& operator[](size_t i) { return data_[i]; }
  const T& operator[](size_t i) const { return data_[i]; }
  // The index of `count` new elements, or -1 when full.
  int64_t Allocate(size_t count) {
    const size_t first = size_.fetch_add(count, std::memory_order_relaxed);
    if (first + count > capacity_) return -1;
    for (size_t i = 0; i < count; ++i) new (&data_[first + i]) T();
    return static_cast<int64_t>(first);
  }
  // Constructs `count` elements at `first` without allocating (a parallel array indexed like another arena).
  void Construct(size_t first, size_t count) {
    for (size_t i = 0; i < count; ++i) new (&data_[first + i]) T();
  }
  size_t size() const { return std::min(size_.load(std::memory_order_relaxed), capacity_); }
  size_t capacity() const { return capacity_; }
  void Clear() { size_.store(0); }

 private:
  T* data_ = nullptr;
  size_t capacity_;
  std::atomic<size_t> size_{0};
};

inline void CpuRelax() { __builtin_ia32_pause(); }

// Values are for the side to move at the node, in [-1, 1].
struct Edge {
  Move move;
  std::atomic<int32_t> child{-1};  // -1: none, -2: being created
};

// Per edge, parallel to the edges (edge 0 is the root's own, a pseudo-edge): the policy, the network's value of
// the move for the mover (NaN if none), and the statistics of the child it leads to, from the child's side to move.
// Visits and virtual loss share one word (one atomic add per visit), the value sum is fixed-point (an atomic add,
// no compare-exchange loop).
struct EdgeStats {
  float p = 0;
  float mq = 0;
  std::atomic<uint64_t> nv{0};  // visits << 32 | virtual loss
  std::atomic<int64_t> w{0};    // value sum * kValueScale
};
constexpr double kValueScale = 1 << 24;
constexpr uint64_t kVisit = (uint64_t{1} << 32) - 1;  // adds a visit and removes a virtual loss
inline uint32_t Visits(uint64_t nv) { return static_cast<uint32_t>(nv >> 32); }
inline uint32_t VirtualLoss(uint64_t nv) { return static_cast<uint32_t>(nv); }

enum class State : uint8_t { kNew, kValued, kExpanded, kTerminal };

struct Node {
  int32_t first_edge = 0;
  int32_t board = -1;  // LazyStoredBoards: an expanded node's position (index in `boards_`), set before it is published
  uint16_t count = 0;
  // Owner thread: one past the highest move index ever descended. Moves from here on are unvisited, and the moves
  // are in decreasing policy, so Pick needs to look only at [0, reach] (the first unvisited move is at most `reach`).
  std::atomic<uint16_t> reach{0};
  std::atomic<State> state{State::kNew};
  std::atomic<uint32_t> claim{0};   // 1 while a request for this node waits for the network
  std::atomic<uint32_t> claims{0};  // requests ever made for this node (each claim's number)
  // Owner thread only (LazyLinks): the last claim whose result was applied, and that result's value.
  uint32_t done_claim = 0;
  float link_value = 0;
  float terminal_value = 0;
};

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr auto kAcquire = std::memory_order_acquire;
constexpr auto kRelease = std::memory_order_release;

struct Pending {
  int32_t node;
  bool expand;
  std::vector<int32_t> path;  // the edges from the root (edge 0, the root's own) to the node
  MoveList moves;
  std::vector<float> p, mq;
  float q = 0, d = 0, m = 0;
  bool cached = false;
  std::vector<Move> path_moves;  // the moves from the root
  bool check_terminal = false, terminal = false;  // a new node: its game-over check is done with the position
  float terminal_value = 0;
  double estimate = 0;  // MACs reserved at gathering
  bool sorted = false;  // moves already in decreasing policy
  uint32_t claim = 0;   // this request's claim number on its node
  Position pos;         // LazyStoredBoards: the node's position, built by Prepare
  int32_t board = -1;   // LazyStoredBoards: an expansion's stored position (index in `boards_`)
  bool noop = false;    // a claim given up at once (the node changed meanwhile): nothing to evaluate
};

// Room left in the arenas before the search stops: every thread's batch of visits creates at most one node per
// visit and expands at most one node (up to 218 moves) per visit.
constexpr size_t kNodeMargin = 1 << 20, kEdgeMargin = 1 << 23;

class LazySearch : public SearchBase {
 public:
  LazySearch(UciResponder* responder, const OptionsDict* options)
      : SearchBase(responder), options_(options), params_(*options), nodes_(1 << 23), edges_(1 << 26),
        stats_(1 << 26), boards_(1 << 22) {}
  ~LazySearch() override {
    AbortSearch();
    WaitSearch();
  }
  void NewGame() override { WaitSearch(); }
  void SetPosition(const GameState& state) override {
    WaitSearch();
    positions_ = state.GetPositions();
  }
  void StartClock() override { start_ = Clock::now(); }
  void StartSearch(const GoParams& go) override {
    WaitSearch();
    params_ = Params(*options_);
    if (start_ == Clock::time_point{}) start_ = Clock::now();
    stop_.store(false);
    responded_.store(false);
    nodes_limit_ = go.nodes ? *go.nodes : 0;
    movetime_ = go.movetime ? *go.movetime / 1000.0 : 0;
    infinite_ = go.infinite || go.ponder;
    thread_ = std::thread([this] { Run(); });
  }
  void WaitSearch() override {
    if (thread_.joinable()) thread_.join();
  }
  void StopSearch() override { stop_.store(true); }
  void AbortSearch() override {
    responded_.store(true);
    StopSearch();
  }

 private:
  // Ends a visit along the edges `path` (root first): removes its virtual loss and, if `count`, adds the value `v`
  // (for the side to move at the last node, alternating sign upwards), visit and virtual loss in one add.
  // `times` visits at once (a request and the visits linked to it share the path).
  void Finish(const int32_t* path, size_t length, float v, bool count, uint32_t times = 1) {
    if (times == 0) return;
    const int64_t w = static_cast<int64_t>(std::llround(v * kValueScale)) * times;
    for (size_t i = length; i-- > 0;) {
      EdgeStats& s = stats_[path[i]];
      if (count) {
        Bump(s.nv, kVisit * times);
        Bump(s.w, (i % 2 == (length - 1) % 2) ? w : -w);
      } else {
        Bump(s.nv, uint64_t{0} - times);
      }
    }
  }

  // Releases a request's claim on `node`; returns the visits that were linked to it.
  uint32_t Release(Node& node) {
    if (shared_) return node.claim.exchange(0, std::memory_order_acq_rel) >> 1;
    const uint32_t word = node.claim.load(kRelaxed);
    node.claim.store(0, kRelaxed);
    return word >> 1;
  }

  // ---- virtual links (owner thread) ----
  // A visit that reached a node while one of its requests waited for the network is linked to that request (claim
  // `target`). It is backed up as if its own thread had evaluated the node: with that request's value, when the
  // owner applies the linking thread's batch, or when the request's result comes in if that is later.
  struct WaitingLink {
    std::vector<int32_t> path;
    uint32_t target;
    uint32_t times;
  };
  void ResolveLink(int32_t node, std::vector<int32_t>& path, uint32_t target, uint32_t times) {
    Node& n = nodes_[node];
    if (n.done_claim >= target) {
      Finish(path.data(), path.size(), n.link_value, true, times);
      return;
    }
    waiting_links_[node].push_back(WaitingLink{std::move(path), target, times});
  }
  // The result of claim `claim` on `node` is in (value `v`): links waiting for it are backed up.
  void CompleteClaim(int32_t node, uint32_t claim, float v) {
    Node& n = nodes_[node];
    if (claim > n.done_claim) {
      n.done_claim = claim;
      n.link_value = v;
    }
    auto it = waiting_links_.find(node);
    if (it == waiting_links_.end()) return;
    auto& list = it->second;
    size_t kept = 0;
    for (size_t i = 0; i < list.size(); ++i) {
      if (list[i].target <= n.done_claim) {
        Finish(list[i].path.data(), list[i].path.size(), n.link_value, true, list[i].times);
      } else {
        list[kept++] = std::move(list[i]);
      }
    }
    list.resize(kept);
    if (list.empty()) waiting_links_.erase(it);
  }

  // Descends edge `e`: creates the child on its first visit (the thread that wins the edge), adds the virtual loss.
  // Returns the child, or -1 if the node arena is full.
  int32_t Step(int32_t e, uint32_t times = 1) {
    Edge& edge = edges_[e];
    if (!shared_) {  // the owner thread alone: no compare-exchange
      int32_t c = edge.child.load(kRelaxed);
      if (c < 0) {
        const int64_t index = nodes_.Allocate(1);
        if (index < 0) {
          full_.store(true);
          return -1;
        }
        c = static_cast<int32_t>(index);
        edge.child.store(c, kRelease);
      }
      Bump(stats_[e].nv, uint64_t{times});
      return c;
    }
    int32_t c = edge.child.load(kAcquire);
    while (c < 0) {
      int32_t expected = -1;
      if (c == -1 && edge.child.compare_exchange_strong(expected, -2, kAcquire)) {
        const int64_t index = nodes_.Allocate(1);
        if (index < 0) {
          edge.child.store(-1, kRelease);
          full_.store(true);
          return -1;
        }
        c = static_cast<int32_t>(index);
        edge.child.store(c, kRelease);
        break;
      }
      if (full_.load(kRelaxed)) return -1;
      CpuRelax();
      c = edge.child.load(kAcquire);
    }
    stats_[e].nv.fetch_add(times, kRelaxed);
    return c;
  }

  // The child to visit from `index`, reached by edge `edge`.
  int Pick(int32_t index, int32_t edge) const {
    const Node& n = nodes_[index];
    const uint64_t own = stats_[edge].nv.load(kRelaxed);
    const uint32_t nn = Visits(own);
    const uint32_t visits = nn + VirtualLoss(own);
    const float parent_q = nn ? static_cast<float>(stats_[edge].w.load(kRelaxed) / (kValueScale * nn)) : 0.f;
    const float cpuct =
        params_.cpuct + params_.cpuct_factor * std::log1p(static_cast<float>(visits) / params_.cpuct_base);
    const float factor = cpuct * std::sqrt(static_cast<float>(std::max<uint32_t>(visits > 0 ? visits - 1 : 0, 1)));
    constexpr float kInvScale = static_cast<float>(1.0 / kValueScale);
    const EdgeStats* edges = &stats_[n.first_edge];
    if (params_.seed_weight <= 0) {
      // One pass: visited children are scored as they come; the edges are sorted by policy, so the best unvisited
      // child is the first one (its score, fpu + factor * p, needs the visited policy, known after the pass).
      float visited_policy = 0;
      int best = -1, first_unvisited = -1;
      float best_score = -std::numeric_limits<float>::infinity();
      const int scan = n.reach.load(kRelaxed);  // moves past `reach` were never visited
      for (int k = 0; k < scan; ++k) {
        const EdgeStats& e = edges[k];
        const uint64_t nv = e.nv.load(kRelaxed);
        if (nv) {
          const uint32_t vl = VirtualLoss(nv);
          const uint32_t cn = Visits(nv) + vl;
          visited_policy += e.p;
          const float q = (-static_cast<float>(e.w.load(kRelaxed)) * kInvScale - static_cast<float>(vl)) /
                          static_cast<float>(cn);
          const float score = q + factor * e.p / (1.0f + cn);
          if (score > best_score) {
            best_score = score;
            best = k;
          }
        } else if (first_unvisited < 0) {
          first_unvisited = k;
        }
      }
      if (first_unvisited < 0 && scan < n.count) first_unvisited = scan;
      if (first_unvisited >= 0) {
        const float fpu = parent_q - params_.fpu * std::sqrt(visited_policy);
        const float score = fpu + factor * edges[first_unvisited].p;
        if (best < 0 || score > best_score || (score == best_score && first_unvisited < best)) best = first_unvisited;
      }
      return best < 0 ? 0 : best;
    }
    float visited_policy = 0;
    for (int k = 0; k < n.count; ++k) {
      if (edges[k].nv.load(kRelaxed)) visited_policy += edges[k].p;
    }
    const float fpu = parent_q - params_.fpu * std::sqrt(visited_policy);
    int best = 0;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < n.count; ++k) {
      const EdgeStats& e = edges[k];
      const uint64_t nv = e.nv.load(kRelaxed);
      const uint32_t vl = VirtualLoss(nv);
      const uint32_t cn = Visits(nv) + vl;
      float q;
      if (cn > 0) {
        q = (-static_cast<float>(e.w.load(kRelaxed)) * kInvScale - static_cast<float>(vl)) / static_cast<float>(cn);
      } else if (e.mq == e.mq) {
        q = params_.seed_weight * (e.mq - params_.seed_reduction) + (1 - params_.seed_weight) * fpu;
      } else {
        q = fpu;
      }
      const float score = q + factor * e.p / (1.0f + cn);
      if (score > best_score) {
        best_score = score;
        best = k;
      }
    }
    return best;
  }

  // Whether a visit that reaches this valued node (by edge `edge`) expands it (the root: always).
  bool ReadyToExpand(int32_t index, int32_t edge) const {
    return index == 0 || !params_.lazy ||
           Visits(stats_[edge].nv.load(kRelaxed)) >= static_cast<uint32_t>(params_.expand_visits);
  }

  // The moves of an expansion in decreasing policy (stable: equal policies keep the move generator's order).
  static void SortByPolicy(Pending& pe) {
    const size_t count = pe.moves.size();
    for (size_t i = 1; i < count; ++i) {
      const float p = pe.p[i], mq = pe.mq[i];
      const Move m = pe.moves[i];
      size_t j = i;
      for (; j > 0 && pe.p[j - 1] < p; --j) {
        pe.p[j] = pe.p[j - 1];
        pe.mq[j] = pe.mq[j - 1];
        pe.moves[j] = pe.moves[j - 1];
      }
      pe.p[j] = p;
      pe.mq[j] = mq;
      pe.moves[j] = m;
    }
    pe.sorted = true;
  }

  // ---- one visit ----------------------------------------------------------------------------------------------

  enum class Visit { kDone, kRequest, kCollision };

  // One visit on the shared tree: descends to a node that needs an evaluation (claimed and queued in
  // `out[used++]`), or ends at a terminal or a free re-visit (backed up now). Entries past `used` keep their buffers.
  // A backup a traversal thread leaves to the owner (a terminal or a free re-visit).
  struct Deferred {
    std::vector<int32_t> path;
    float value;
    int32_t node = -1;    // a link: the node, and the claim it waits for (value unused)
    uint32_t target = 0;
    uint32_t times = 1;   // visits sharing this path
  };

  // `deferred` (traversal threads): terminals and free re-visits are queued there for the owner instead of backed up.
  Visit Gather(std::vector<Pending>& out, size_t& used, std::vector<int32_t>& path,
               std::vector<Deferred>* deferred = nullptr, size_t* deferred_used = nullptr) {
    auto backup = [&](float v) {
      if (!deferred) {
        Finish(path.data(), path.size(), v, true);
        return;
      }
      if (*deferred_used == deferred->size()) deferred->emplace_back();
      Deferred& d = (*deferred)[(*deferred_used)++];
      d.path.assign(path.begin(), path.end());
      d.value = v;
      d.node = -1;
      d.times = 1;
    };
    path.assign(1, 0);
    Bump(stats_[0].nv, uint64_t{1});
    int32_t node = 0, edge = 0;
    State state;
    while ((state = nodes_[node].state.load(kAcquire)) == State::kExpanded) {
      Node& current = nodes_[node];
      const int k = Pick(node, edge);
      if (shared_) {
        uint16_t r = current.reach.load(kRelaxed);
        while (k >= r && !current.reach.compare_exchange_weak(r, static_cast<uint16_t>(k + 1), kRelaxed)) {
        }
      } else if (k >= current.reach.load(kRelaxed)) {
        current.reach.store(static_cast<uint16_t>(k + 1), kRelaxed);
      }
      const int32_t e = current.first_edge + k;
      const int32_t child = Step(e);
      if (child < 0) {
        Finish(path.data(), path.size(), 0, false);
        return Visit::kCollision;
      }
      path.push_back(e);
      node = child;
      edge = e;
    }
    Node& leaf = nodes_[node];
    if (state == State::kTerminal) {
      backup(leaf.terminal_value);
      terminals_.fetch_add(1, kRelaxed);
      return Visit::kDone;
    }
    if (state == State::kValued && !ReadyToExpand(node, edge)) {
      // Not yet worth an expansion: its value counts again, for free.
      const uint32_t n = Visits(stats_[edge].nv.load(kRelaxed));
      if (n > 0) {
        backup(static_cast<float>(stats_[edge].w.load(kRelaxed) / (kValueScale * n)));
        return Visit::kDone;
      }
    }
    uint32_t before;
    if (shared_) {
      before = leaf.claim.fetch_or(1, std::memory_order_acq_rel);
    } else {
      before = leaf.claim.load(kRelaxed);
      if (!(before & 1)) leaf.claim.store(before | 1, kRelaxed);
    }
    const bool linking = params_.links && deferred != nullptr;  // traversal threads only
    if (before & 1) {
      if (linking) {
        // Link to the waiting request: the virtual loss stays on the path; the owner backs this visit up with that
        // request's value when it applies this thread's batch (or when the result comes in, if later).
        const uint32_t target = std::max<uint32_t>(leaf.claims.load(kAcquire), 1);
        if (*deferred_used == deferred->size()) deferred->emplace_back();
        Deferred& d = (*deferred)[(*deferred_used)++];
        d.path.assign(path.begin(), path.end());
        d.value = 0;
        d.node = node;
        d.target = target;
        d.times = 1;
        links_.fetch_add(1, kRelaxed);
        return Visit::kDone;
      }
      Finish(path.data(), path.size(), 0, false);
      return Visit::kCollision;
    }
    const uint32_t claim = leaf.claims.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (leaf.state.load(kAcquire) != state) {
      // Another thread finished this node between the descent and the claim: let the next visit see it. With links,
      // visits may have linked to this claim already: it goes to the owner as a no-op request that resolves them.
      if (!linking) {
        Release(leaf);
        Finish(path.data(), path.size(), 0, false);
        return Visit::kDone;
      }
      AddNoop(out, used, node, claim, path);
      return Visit::kDone;
    }
    AddRequest(out, used, node, state, claim, path);
    return Visit::kRequest;
  }

  // A claim given up at once (the node changed between the descent and the claim): the owner undoes the claimer's
  // visit and resolves the links to the claim.
  void AddNoop(std::vector<Pending>& out, size_t& used, int32_t node, uint32_t claim,
               const std::vector<int32_t>& path) {
    if (used == out.size()) out.emplace_back();
    Pending& pe = out[used++];
    pe.node = node;
    pe.noop = true;
    pe.claim = claim;
    pe.expand = false;
    pe.check_terminal = false;
    pe.terminal = false;
    pe.cached = false;
    pe.sorted = false;
    pe.estimate = 0;
    pe.path.assign(path.begin(), path.end());
    pe.moves.clear();
    pe.p.clear();
    pe.mq.clear();
    pe.path_moves.clear();
    if (tl_stream_) StreamFeed(*tl_stream_, used);
  }

  // A request for the network: the value of a new node, or the expansion of a valued one.
  void AddRequest(std::vector<Pending>& out, size_t& used, int32_t node, State state, uint32_t claim,
                  const std::vector<int32_t>& path) {
    if (used == out.size()) out.emplace_back();
    Pending& pe = out[used++];
    pe.node = node;
    pe.noop = false;
    pe.claim = claim;
    pe.expand = !params_.lazy || state == State::kValued;
    pe.check_terminal = state == State::kNew;
    pe.terminal = false;
    pe.terminal_value = 0;
    pe.q = pe.d = pe.m = 0;
    pe.cached = false;
    pe.sorted = false;
    pe.path.assign(path.begin(), path.end());
    pe.moves.clear();
    pe.p.clear();
    pe.mq.clear();
    pe.path_moves.clear();
    pe.board = -1;
    if (!stored_boards_)
      for (size_t i = 1; i < path.size(); ++i) pe.path_moves.push_back(edges_[path[i]].move);
    pe.estimate = pe.expand ? ExpandMacs(32) : kValueMacs;
    AddAtomic(inflight_macs_, pe.estimate);
    if (tl_stream_) StreamFeed(*tl_stream_, used);
  }

  // ---- streamed batch (LazyStream): network inputs go to the GPU while the batch is still being descended ----
  struct Stream {
    std::vector<Pending>* pending = nullptr;
    std::vector<std::unique_ptr<BackendComputation>> parts;
    BackendComputation* cur = nullptr;  // the part being filled
    size_t begin = 0, prepared = 0;     // the current part's first entry; entries prepared so far
    double macs = 0;
    int64_t values = 0, expansions = 0, hits = 0;
    void Reset(std::vector<Pending>* p) {
      pending = p;
      parts.clear();
      cur = nullptr;
      begin = prepared = 0;
      macs = 0;
      values = expansions = hits = 0;
    }
  };
  static constexpr size_t kStreamParts = 4;  // per batch at most (each holds a GPU stream context until its result)
  inline static thread_local Stream* tl_stream_ = nullptr;
  // Prepares the entries added since the last call; sends the part to the GPU once it has `stream` inputs.
  void StreamFeed(Stream& st, size_t used) {
    for (; st.prepared < used; ++st.prepared) {
      if (!st.cur) {
        st.parts.push_back(backend_->CreateComputation());
        st.cur = st.parts.back().get();
        st.begin = st.prepared;
      }
      PrepareStored((*st.pending)[st.prepared], st.cur, st.macs, st.values, st.expansions, st.hits, true);
    }
    if (st.cur && st.parts.size() < kStreamParts && st.cur->UsedBatchSize() >= params_.stream) StreamLaunch(st);
  }
  // Starts the current part on the GPU and runs its game-over checks meanwhile.
  void StreamLaunch(Stream& st) {
    if (!st.cur) return;
    if (st.cur->UsedBatchSize() > 0) st.cur->ComputeAsync();
    for (size_t i = st.begin; i < st.prepared; ++i) CheckTerminal((*st.pending)[i], st.macs, st.values, st.hits);
    st.cur = nullptr;
    st.begin = st.prepared;
  }

  // ---- batch descent (traversal threads, LazyLinks) ----------------------------------------------------------------

  // A node's children as the batch sees them while it shares out its visits (local copies: read once).
  struct Level {
    std::vector<float> p, value, q, pu;      // policy, value sum for the mover, q and p / (1 + visits) with losses
    std::vector<uint32_t> base, loss, add;  // visits + virtual losses before the batch, losses before, the batch's
    std::vector<uint8_t> visited;
  };

  // A deferred entry of the batch: a backup (`node` -1) or `times` visits linked to claim `target` on `node`.
  void Defer(std::vector<Deferred>& deferred, size_t& deferred_used, const std::vector<int32_t>& path, float v,
             int32_t node, uint32_t target, uint32_t times) {
    if (deferred_used == deferred.size()) deferred.emplace_back();
    Deferred& d = deferred[deferred_used++];
    d.path.assign(path.begin(), path.end());
    d.value = v;
    d.node = node;
    d.target = target;
    d.times = times;
  }

  // `m` visits arrive at `node` by edge `edge` (their virtual losses already on the path): an expanded node shares
  // them among its children, picking for each visit in turn the child Pick would choose with the earlier visits'
  // virtual losses added; a leaf ends them all as Gather ends one visit (with links for the visits after the first).
  void Descend(int32_t node, int32_t edge, uint32_t m, std::vector<int32_t>& path, size_t depth,
               std::vector<Level>& levels, std::vector<Pending>& out, size_t& used, std::vector<Deferred>& deferred,
               size_t& deferred_used) {
    Node& n = nodes_[node];
    const State state = n.state.load(kAcquire);
    if (m == 1) {  // one visit: the plain descent (Pick reads the node as cheaply as it gets)
      Single(node, edge, state, path, out, used, deferred, deferred_used);
      return;
    }
    if (state == State::kExpanded) {
      if (levels.size() <= depth) levels.resize(depth + 1);
      Level& L = levels[depth];
      const int count = n.count;
      L.p.resize(count);
      L.value.resize(count);
      L.q.resize(count);
      L.pu.resize(count);
      L.base.resize(count);
      L.loss.resize(count);
      L.add.assign(count, 0);
      L.visited.resize(count);
      constexpr float kInvScale = static_cast<float>(1.0 / kValueScale);
      const EdgeStats* edges = &stats_[n.first_edge];
      int scan = std::min<int>(n.reach.load(kRelaxed), count);
      float visited_policy = 0;
      int first_unvisited = -1;
      auto load = [&](int k) {
        const EdgeStats& e = edges[k];
        const uint64_t nv = e.nv.load(kRelaxed);
        L.p[k] = e.p;
        L.visited[k] = nv != 0;
        if (nv) {
          L.loss[k] = VirtualLoss(nv);
          L.base[k] = Visits(nv) + L.loss[k];
          L.value[k] = -static_cast<float>(e.w.load(kRelaxed)) * kInvScale;
          visited_policy += L.p[k];
        } else {
          L.loss[k] = L.base[k] = 0;
          L.value[k] = 0;
        }
      };
      for (int k = 0; k < scan; ++k) load(k);
      auto refresh = [&](int k) {  // q and p / (1 + visits) of a visited child, with the batch's losses
        const uint32_t loss = L.loss[k] + L.add[k];
        const uint32_t cn = L.base[k] + L.add[k];
        L.q[k] = (L.value[k] - static_cast<float>(loss)) / static_cast<float>(cn);
        L.pu[k] = L.p[k] / (1.0f + cn);
      };
      for (int k = 0; k < scan; ++k) {
        if (L.visited[k]) {
          refresh(k);
        } else if (first_unvisited < 0) {
          first_unvisited = k;
        }
      }
      auto next_unvisited = [&](int from) {  // the first unvisited move at or after `from` (loading moves past scan)
        for (int k = from; k < count; ++k) {
          if (k >= scan) {
            load(k);
            scan = k + 1;
            if (L.visited[k]) refresh(k);
          }
          if (!L.visited[k]) return k;
        }
        return -1;
      };
      if (first_unvisited < 0) first_unvisited = next_unvisited(scan);
      const uint64_t own = stats_[edge].nv.load(kRelaxed);
      const uint32_t nn = Visits(own);
      const uint32_t before = nn + VirtualLoss(own) - std::min<uint32_t>(VirtualLoss(own), m);  // without this batch
      const float parent_q = nn ? static_cast<float>(stats_[edge].w.load(kRelaxed) / (kValueScale * nn)) : 0.f;
      for (uint32_t j = 1; j <= m; ++j) {
        const uint32_t visits = before + j;
        const float cpuct =
            params_.cpuct + params_.cpuct_factor * std::log1p(static_cast<float>(visits) / params_.cpuct_base);
        const float factor = cpuct * std::sqrt(static_cast<float>(std::max<uint32_t>(visits - 1, 1)));
        int best = -1;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < scan; ++k) {
          if (!L.visited[k]) continue;
          const float score = L.q[k] + factor * L.pu[k];
          if (score > best_score) {
            best_score = score;
            best = k;
          }
        }
        if (first_unvisited >= 0) {
          const float fpu = parent_q - params_.fpu * std::sqrt(visited_policy);
          const float score = fpu + factor * L.p[first_unvisited];
          if (best < 0 || score > best_score || (score == best_score && first_unvisited < best)) best = first_unvisited;
        }
        if (best < 0) best = 0;
        ++L.add[best];
        if (!L.visited[best]) {
          L.visited[best] = 1;
          visited_policy += L.p[best];
          if (best == first_unvisited) first_unvisited = next_unvisited(best + 1);
        }
        refresh(best);
      }
      int top = -1;
      for (int k = scan - 1; k >= 0 && top < 0; --k)
        if (L.add[k]) top = k;
      if (top >= 0) {
        uint16_t r = n.reach.load(kRelaxed);
        while (top >= r && !n.reach.compare_exchange_weak(r, static_cast<uint16_t>(top + 1), kRelaxed)) {
        }
      }
      for (int k = 0; k <= top; ++k) {
        const uint32_t times = levels[depth].add[k];  // `levels` may grow below: index it afresh
        if (!times) continue;
        const int32_t e = n.first_edge + k;
        path.push_back(e);
        const int32_t child = Step(e, times);
        if (child < 0) {
          Finish(path.data(), path.size() - 1, 0, false, times);  // the arena is full: the search stops
          path.pop_back();
          continue;
        }
        Descend(child, e, times, path, depth + 1, levels, out, used, deferred, deferred_used);
        path.pop_back();
      }
      return;
    }
    Leaf(node, edge, state, m, path, out, used, deferred, deferred_used);
  }

  // One visit from `node` (reached by `edge`) down to a leaf; `path` is restored on return.
  void Single(int32_t node, int32_t edge, State state, std::vector<int32_t>& path, std::vector<Pending>& out,
              size_t& used, std::vector<Deferred>& deferred, size_t& deferred_used) {
    const size_t mark = path.size();
    while (state == State::kExpanded) {
      Node& current = nodes_[node];
      const int k = Pick(node, edge);
      uint16_t r = current.reach.load(kRelaxed);
      while (k >= r && !current.reach.compare_exchange_weak(r, static_cast<uint16_t>(k + 1), kRelaxed)) {
      }
      const int32_t e = current.first_edge + k;
      const int32_t child = Step(e);
      if (child < 0) {
        Finish(path.data(), path.size(), 0, false);  // the arena is full: the search stops
        path.resize(mark);
        return;
      }
      path.push_back(e);
      node = child;
      edge = e;
      state = nodes_[node].state.load(kAcquire);
    }
    Leaf(node, edge, state, 1, path, out, used, deferred, deferred_used);
    path.resize(mark);
  }

  // `m` visits end at the leaf `node` (state `state`, reached by `edge`): a terminal or free re-visits are deferred
  // backups; otherwise one request (or a link to the request already waiting) and links for the other visits.
  void Leaf(int32_t node, int32_t edge, State state, uint32_t m, std::vector<int32_t>& path,
            std::vector<Pending>& out, size_t& used, std::vector<Deferred>& deferred, size_t& deferred_used) {
    Node& n = nodes_[node];
    if (state == State::kTerminal) {
      Defer(deferred, deferred_used, path, n.terminal_value, -1, 0, m);
      terminals_.fetch_add(m, kRelaxed);
      return;
    }
    if (state == State::kValued && !ReadyToExpand(node, edge)) {
      const uint32_t visits = Visits(stats_[edge].nv.load(kRelaxed));
      if (visits > 0) {  // free re-visits, all of them (deferred visits add no visits before the owner applies them)
        revisits_.fetch_add(m, kRelaxed);
        Defer(deferred, deferred_used, path,
              static_cast<float>(stats_[edge].w.load(kRelaxed) / (kValueScale * visits)), -1, 0, m);
        return;
      }
    }
    const uint32_t word = n.claim.fetch_or(1, std::memory_order_acq_rel);
    if (word & 1) {  // another request waits for this node: every visit links to it
      Defer(deferred, deferred_used, path, 0, node, std::max<uint32_t>(n.claims.load(kAcquire), 1), m);
      links_.fetch_add(m, kRelaxed);
      return;
    }
    const uint32_t claim = n.claims.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (n.state.load(kAcquire) != state) {
      AddNoop(out, used, node, claim, path);
    } else {
      AddRequest(out, used, node, state, claim, path);
    }
    if (m > 1) {  // the batch's other visits to this node link to its own request
      Defer(deferred, deferred_used, path, 0, node, claim, m - 1);
      links_.fetch_add(m - 1, kRelaxed);
    }
  }

  // The position, the game-over check, the moves and the request.
  // `history` holds the root positions (`base` of them) and then the moves in `current`: only the part of the
  // path that differs from the previous request is replayed.
  void Prepare(PositionHistory& history, int base, std::vector<Move>& current, Pending& pe,
               BackendComputation* computation, double& macs, int64_t& values, int64_t& expansions, int64_t& hits) {
    if (pe.noop) return;
    const bool profile = params_.profile;
    Clock::time_point t0, t1;
    if (profile) t0 = Clock::now();
    auto lap = [&](std::atomic<double>& total) {
      t1 = Clock::now();
      AddAtomic(total, std::chrono::duration<double>(t1 - t0).count());
      t0 = t1;
    };
    size_t common = 0;
    while (common < current.size() && common < pe.path_moves.size() && current[common] == pe.path_moves[common])
      ++common;
    if (common < current.size()) {
      history.Trim(base + static_cast<int>(common));
      current.resize(common);
    }
    for (size_t i = common; i < pe.path_moves.size(); ++i) {
      history.Append(pe.path_moves[i]);
      current.push_back(pe.path_moves[i]);
    }
    if (profile) lap(prof_replay_);
    float value;
    if (pe.check_terminal && Terminal(history, &value)) {
      pe.terminal = true;
      pe.terminal_value = value;
      if (profile) lap(prof_terminal_);
      return;
    }
    if (profile) lap(prof_terminal_);
    if (pe.expand) {
      pe.moves = history.Last().GetBoard().GenerateLegalMoves();
      pe.p.assign(pe.moves.size(), 0.f);
      pe.mq.assign(pe.moves.size(), std::numeric_limits<float>::quiet_NaN());
      if (profile) lap(prof_movegen_);
    }
    const auto r = computation->AddInput(
        EvalPosition{history.GetPositions(), pe.expand ? std::span<const Move>(pe.moves) : std::span<const Move>{}},
        EvalResultPtr{.q = &pe.q, .d = &pe.d, .m = &pe.m, .p = pe.p, .mq = pe.mq});
    if (profile) lap(pe.expand ? prof_encode_expand_ : prof_encode_value_);
    pe.cached = r == BackendComputation::FETCHED_IMMEDIATELY;
    if (pe.cached) {
      ++hits;
    } else {
      macs += pe.expand ? ExpandMacs(pe.moves.size()) : kValueMacs;
    }
    (pe.expand ? expansions : values) += 1;
  }

  // The node at depth `i` of a request's path (0: the root).
  int32_t PathNode(const Pending& pe, size_t i) const { return edges_[pe.path[i]].child.load(kAcquire); }

  // As PositionHistory::ComputeLastMoveRepetitions for the game followed by the path's positions: the ancestors'
  // positions are stored (every node above a leaf is expanded), the game's are `positions_` (its last is the root).
  int Repetitions(const Pending& pe, const Position& last, int* cycle_length) const {
    *cycle_length = 0;
    if (last.GetRule50Ply() < 4) return 0;
    const int g = static_cast<int>(positions_.size());
    const int depth = static_cast<int>(pe.path.size()) - 1;
    const int length = g + depth;  // the leaf is position length - 1
    for (int idx = length - 5; idx >= 0; idx -= 2) {
      const Position& pos = idx >= g - 1 ? boards_[nodes_[PathNode(pe, idx - (g - 1))].board] : positions_[idx];
      if (pos.GetBoard() == last.GetBoard()) {
        *cycle_length = length - 1 - idx;
        return 1 + pos.GetRepetitions();
      }
      if (pos.GetRule50Ply() < 2) return 0;
    }
    return 0;
  }

  // Prepare with stored positions (LazyStoredBoards): the parent's position plus one move.
  // `defer_terminal`: the game-over check is left to CheckTerminal (after the network call has started).
  void PrepareStored(Pending& pe, BackendComputation* computation, double& macs, int64_t& values,
                     int64_t& expansions, int64_t& hits, bool defer_terminal = false) {
    if (pe.noop) return;
    const bool profile = params_.profile;
    Clock::time_point t0, t1;
    if (profile) t0 = Clock::now();
    auto lap = [&](std::atomic<double>& total) {
      t1 = Clock::now();
      AddAtomic(total, std::chrono::duration<double>(t1 - t0).count());
      t0 = t1;
    };
    const size_t depth = pe.path.size() - 1;
    if (depth == 0) {
      pe.pos = positions_.back();
    } else {
      pe.pos = Position(boards_[nodes_[PathNode(pe, depth - 1)].board], edges_[pe.path[depth]].move);
      int cycle_length;
      const int repetitions = Repetitions(pe, pe.pos, &cycle_length);
      pe.pos.SetRepetitions(repetitions, cycle_length);
    }
    if (profile) lap(prof_replay_);
    float value;
    if (!defer_terminal && pe.check_terminal && Terminal(pe.pos, &value)) {
      pe.terminal = true;
      pe.terminal_value = value;
      if (profile) lap(prof_terminal_);
      return;
    }
    if (profile && !defer_terminal) lap(prof_terminal_);
    if (pe.expand) {
      pe.moves = pe.pos.GetBoard().GenerateLegalMoves();
      pe.p.assign(pe.moves.size(), 0.f);
      pe.mq.assign(pe.moves.size(), std::numeric_limits<float>::quiet_NaN());
      if (depth == 0) {
        pe.board = nodes_[0].board;
      } else {
        const int64_t slot = boards_.Allocate(1);  // published with the expansion (Apply)
        if (slot >= 0) {
          boards_[slot] = pe.pos;
          pe.board = static_cast<int32_t>(slot);
        } else {
          full_.store(true);
        }
      }
      if (profile) lap(prof_movegen_);
    }
    const auto r = computation->AddInput(
        EvalPosition{std::span<const Position>(&pe.pos, 1),
                     pe.expand ? std::span<const Move>(pe.moves) : std::span<const Move>{}},
        EvalResultPtr{.q = &pe.q, .d = &pe.d, .m = &pe.m, .p = pe.p, .mq = pe.mq});
    if (profile) lap(pe.expand ? prof_encode_expand_ : prof_encode_value_);
    pe.cached = r == BackendComputation::FETCHED_IMMEDIATELY;
    if (pe.cached) {
      ++hits;
    } else {
      macs += pe.expand ? ExpandMacs(pe.moves.size()) : kValueMacs;
    }
    (pe.expand ? expansions : values) += 1;
  }

  // The deferred game-over check of a new node (its value request already went to the network: a game-over
  // node's result is ignored, and it is not counted as an evaluation).
  void CheckTerminal(Pending& pe, double& macs, int64_t& values, int64_t& hits) {
    float value;
    if (pe.noop || !pe.check_terminal || pe.terminal || !Terminal(pe.pos, &value)) return;
    pe.terminal = true;
    pe.terminal_value = value;
    values -= 1;
    if (pe.cached) {
      hits -= 1;
    } else {
      macs -= kValueMacs;
    }
  }

  // A game-over node or a network result: the node's new state, then the backup, then the claim is released.
  // The value is backed up before a new node is published as valued (a valued node always has visits).
  void Apply(Pending& pe) {
    AddAtomic(inflight_macs_, -pe.estimate);
    Node& n = nodes_[pe.node];
    if (pe.noop) {
      // The claimer's own visit is undone; links to this claim get the node's current value.
      Finish(pe.path.data(), pe.path.size(), 0, false);
      const EdgeStats& s = stats_[pe.path.back()];
      const uint32_t visits = Visits(s.nv.load(kRelaxed));
      const float q = visits ? static_cast<float>(s.w.load(kRelaxed) / (kValueScale * visits)) : 0.f;
      Release(n);
      CompleteClaim(pe.node, pe.claim, q);
      return;
    }
    if (pe.terminal) {
      n.terminal_value = pe.terminal_value;
      Finish(pe.path.data(), pe.path.size(), pe.terminal_value, true);
      n.state.store(State::kTerminal, kRelease);
      Release(n);
      if (links_active_) CompleteClaim(pe.node, pe.claim, pe.terminal_value);
      terminals_.fetch_add(1, kRelaxed);
      return;
    }
    float v = pe.q;
    if (pe.expand) {
      if (!pe.sorted) SortByPolicy(pe);
      const size_t count = pe.moves.size();
      const int64_t first = !count ? 0 : (stored_boards_ && pe.board < 0) ? -1 : edges_.Allocate(count);
      if (first < 0) {
        // Out of room (the search stops): the node stays valued.
        full_.store(true);
        Finish(pe.path.data(), pe.path.size(), v, true);
        n.state.store(State::kValued, kRelease);
        Release(n);
        if (links_active_) CompleteClaim(pe.node, pe.claim, v);
        return;
      }
      stats_.Construct(first, count);
      float best = -1.f;
      for (size_t k = 0; k < count; ++k) {
        edges_[first + k].move = pe.moves[k];
        stats_[first + k].p = pe.p[k];
        stats_[first + k].mq = pe.mq[k];
        if (pe.mq[k] == pe.mq[k]) best = std::max(best, pe.mq[k]);
      }
      if (params_.expand_mix > 0 && count) v = (1 - params_.expand_mix) * v + params_.expand_mix * best;
      n.first_edge = static_cast<int32_t>(first);
      n.count = static_cast<uint16_t>(count);
      n.board = pe.board;
      // A position with no legal moves is caught by the game-over check of its first visit; an expanded node
      // always has moves (the root's are checked before the search).
      Finish(pe.path.data(), pe.path.size(), v, true);
      n.state.store(State::kExpanded, kRelease);
    } else {
      Finish(pe.path.data(), pe.path.size(), v, true);
      n.state.store(State::kValued, kRelease);
    }
    Release(n);
    if (links_active_) CompleteClaim(pe.node, pe.claim, v);  // links to this request that are already due
  }

  static void AddAtomic(std::atomic<double>& a, double x) { a.fetch_add(x, kRelaxed); }
  // An add to tree statistics: atomic when threads share the tree, a plain load and store for the owner thread
  // (the only writer; other readers only report).
  template <typename T>
  void Bump(std::atomic<T>& a, T x) {
    if (shared_) {
      a.fetch_add(x, kRelaxed);
    } else {
      a.store(a.load(kRelaxed) + x, kRelaxed);
    }
  }
  uint32_t RootVisits() const { return Visits(stats_[0].nv.load(kRelaxed)); }

  bool OutOfBudget(Clock::time_point start) const {
    if (stop_.load()) return true;
    if (full_.load()) return true;
    if (infinite_) return false;
    if (params_.mac_budget > 0 && macs_.load(kRelaxed) >= params_.mac_budget) return true;
    if (params_.mac_budget <= 0 && nodes_limit_ > 0 && RootVisits() >= static_cast<uint64_t>(nodes_limit_))
      return true;
    if (movetime_ > 0 && Since(start) >= movetime_ - 0.05) return true;
    return false;
  }

  bool Finished(Clock::time_point start, size_t root_moves) const {
    if (nodes_.size() + kNodeMargin > nodes_.capacity() || edges_.size() + kEdgeMargin > edges_.capacity()) return true;
    if (root_moves == 1 && nodes_[0].state.load(kAcquire) == State::kExpanded && !infinite_) return true;
    if (params_.mac_budget > 0 && !stop_.load() && !infinite_ && !full_.load())
      return macs_.load(kRelaxed) >= params_.mac_budget;
    return OutOfBudget(start);
  }

  // ---- threads --------------------------------------------------------------------------------------------------

  // A search thread: gathers a batch of visits on the shared tree, builds the positions, runs the network, applies
  // the results. No lock: other threads gather while this one waits for the GPU.
  // Timing (summed over threads): descent_ms = gathering, position_ms = positions and requests, network_ms = the
  // network call, apply_ms = applying the results.
  void Worker(Clock::time_point start, size_t root_moves) {
    PositionHistory history(positions_);
    history.Reserve(history.GetLength() + 256);
    const int base = history.GetLength();
    std::vector<Move> current;
    std::vector<Pending> pending;
    pending.reserve(params_.batch);  // the backend writes into these entries until the batch is done: no growth
    std::vector<int32_t> path_scratch;
    while (!done_.load(kRelaxed)) {
      if (Finished(start, root_moves)) {
        done_.store(true);
        break;
      }
      const auto t_gather = Clock::now();
      size_t used = 0;
      int collisions = 0;
      std::unique_lock<std::mutex> gather_lock(tree_mutex_, std::defer_lock);
      if (params_.lock) gather_lock.lock();
      for (int visits = 0; visits < params_.batch; ++visits) {
        if (params_.mac_budget > 0 && macs_.load(kRelaxed) + inflight_macs_.load(kRelaxed) >= params_.mac_budget)
          break;
        const Visit r = Gather(pending, used, path_scratch);
        if (r == Visit::kCollision) {
          collisions_.fetch_add(1, kRelaxed);
          if (++collisions > params_.max_collisions) break;
        }
        if (used > 0 && nodes_[0].state.load(kAcquire) != State::kExpanded) break;  // the root first
      }
      if (gather_lock.owns_lock()) gather_lock.unlock();
      const auto t_prepare = Clock::now();
      AddAtomic(descent_seconds_, std::chrono::duration<double>(t_prepare - t_gather).count());
      if (used == 0) {
        std::this_thread::yield();
        continue;
      }
      auto computation = backend_->CreateComputation();
      double macs = 0, seconds = 0;
      int64_t values = 0, expansions = 0, hits = 0;
      for (size_t i = 0; i < used; ++i)
        Prepare(history, base, current, pending[i], computation.get(), macs, values, expansions, hits);
      const auto t_network = Clock::now();
      AddAtomic(position_seconds_, std::chrono::duration<double>(t_network - t_prepare).count());
      if (computation->UsedBatchSize() > 0) {
        computation->ComputeBlocking();
        seconds = Since(t_network);
      }
      AddAtomic(macs_, macs);
      const auto t_apply = Clock::now();
      {
        std::unique_lock<std::mutex> apply_lock(tree_mutex_, std::defer_lock);
        if (params_.lock) apply_lock.lock();
        for (size_t i = 0; i < used; ++i) Apply(pending[i]);
      }
      AddAtomic(apply_seconds_, Since(t_apply));
      values_.fetch_add(values, kRelaxed);
      expansions_.fetch_add(expansions, kRelaxed);
      hits_.fetch_add(hits, kRelaxed);
      AddAtomic(network_seconds_, seconds);
    }
  }

  void RunThreaded(Clock::time_point start, size_t root_moves) {
    done_.store(false);
    inflight_macs_ = 0;
    std::vector<std::thread> workers;
    for (int i = 0; i < params_.threads; ++i) workers.emplace_back([this, start, root_moves] { Worker(start, root_moves); });
    double last_info = 0;
    while (!done_.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      if (Since(start) - last_info > 1.0) {
        last_info = Since(start);
        Report(start);
      }
    }
    for (auto& t : workers) t.join();
  }

  // ---- one tree owner -----------------------------------------------------------------------------------------

  // A batch handed from the owner to a helper and back.
  struct Job {
    std::vector<Pending> pending;
    size_t used = 0;
    double macs = 0, prepare_seconds = 0, network_seconds = 0;
    int64_t values = 0, expansions = 0, hits = 0;
  };

  // The tree lock's scheduling without a lock: this thread alone descends (gathering a batch on a tree nobody else
  // changes) and applies finished batches, between its gathers; `params_.threads` helpers build the positions and
  // run the network. At most `threads` batches are in flight, as with that many threads under the lock. The owner
  // and the helpers exchange batch indices through two queues; the helpers never touch the tree.
  void RunOwner(Clock::time_point start, size_t root_moves) {
    const int slots = std::max(1, params_.threads);
    std::vector<Job> jobs(slots);
    for (Job& job : jobs) job.pending.reserve(params_.batch);  // the backend writes into the entries: no growth
    std::mutex queue_mutex;
    std::condition_variable todo_cv, done_cv;
    std::vector<int> todo, finished, ready;
    bool quit = false;
    auto helper = [&] {
      PositionHistory history(positions_);
      history.Reserve(history.GetLength() + 256);
      const int base = history.GetLength();
      std::vector<Move> current;
      while (true) {
        int id;
        {
          std::unique_lock<std::mutex> lock(queue_mutex);
          todo_cv.wait(lock, [&] { return quit || !todo.empty(); });
          if (todo.empty()) return;
          id = todo.back();
          todo.pop_back();
        }
        Job& job = jobs[id];
        const auto t0 = Clock::now();
        auto computation = backend_->CreateComputation();
        job.macs = 0;
        job.values = job.expansions = job.hits = 0;
        for (size_t i = 0; i < job.used; ++i)
          Prepare(history, base, current, job.pending[i], computation.get(), job.macs, job.values, job.expansions,
                  job.hits);
        const auto t1 = Clock::now();
        if (computation->UsedBatchSize() > 0) computation->ComputeBlocking();
        const auto t2 = Clock::now();
        for (size_t i = 0; i < job.used; ++i)
          if (job.pending[i].expand && !job.pending[i].terminal) SortByPolicy(job.pending[i]);
        job.prepare_seconds = std::chrono::duration<double>(t1 - t0).count();
        job.network_seconds = std::chrono::duration<double>(t2 - t1).count();
        {
          std::lock_guard<std::mutex> lock(queue_mutex);
          finished.push_back(id);
        }
        done_cv.notify_one();
      }
    };
    std::vector<std::thread> helpers;
    for (int i = 0; i < slots; ++i) helpers.emplace_back(helper);
    std::vector<int> free_slots;
    for (int i = slots - 1; i >= 0; --i) free_slots.push_back(i);
    int in_flight = 0;
    bool stopping = false;
    double last_info = 0, idle = 0;
    std::vector<int32_t> path;
    while (true) {
      // Finished batches first: their results go in before the next gather, as under the lock.
      {
        std::lock_guard<std::mutex> lock(queue_mutex);
        ready.swap(finished);
      }
      if (!ready.empty()) {
        const auto t_apply = Clock::now();
        for (int id : ready) {
          Job& job = jobs[id];
          for (size_t i = 0; i < job.used; ++i) Apply(job.pending[i]);
          AddAtomic(macs_, job.macs);
          values_.fetch_add(job.values, kRelaxed);
          expansions_.fetch_add(job.expansions, kRelaxed);
          hits_.fetch_add(job.hits, kRelaxed);
          AddAtomic(position_seconds_, job.prepare_seconds);
          AddAtomic(network_seconds_, job.network_seconds);
          free_slots.push_back(id);
          --in_flight;
        }
        ready.clear();
        AddAtomic(apply_seconds_, Since(t_apply));
      }
      if (!stopping && Finished(start, root_moves)) stopping = true;
      if (stopping && in_flight == 0) break;
      bool sent = false;
      if (!stopping && in_flight < slots) {
        const int id = free_slots.back();
        Job& job = jobs[id];
        job.used = 0;
        const auto t_gather = Clock::now();
        int collisions = 0;
        for (int visits = 0; visits < params_.batch; ++visits) {
          if (params_.mac_budget > 0 && macs_.load(kRelaxed) + inflight_macs_.load(kRelaxed) >= params_.mac_budget)
            break;
          if (params_.mac_budget <= 0 && nodes_limit_ > 0 && !infinite_ &&
              RootVisits() >= static_cast<uint64_t>(nodes_limit_))
            break;
          const Visit r = Gather(job.pending, job.used, path);
          if (r == Visit::kCollision) {
            collisions_.fetch_add(1, kRelaxed);
            if (++collisions > params_.max_collisions) break;
          }
          if (job.used > 0 && nodes_[0].state.load(kRelaxed) != State::kExpanded) break;  // the root first
        }
        AddAtomic(descent_seconds_, Since(t_gather));
        if (job.used > 0) {
          free_slots.pop_back();
          ++in_flight;
          {
            std::lock_guard<std::mutex> lock(queue_mutex);
            todo.push_back(id);
          }
          todo_cv.notify_one();
          sent = true;
        }
      }
      if (!sent && in_flight > 0) {
        // Nothing to gather (all batches in flight, or only collisions): wait for a batch to come back.
        const auto t_wait = Clock::now();
        std::unique_lock<std::mutex> lock(queue_mutex);
        done_cv.wait(lock, [&] { return !finished.empty(); });
        idle += Since(t_wait);
      }
      if (Since(start) - last_info > 1.0) {
        last_info = Since(start);
        idle_seconds_.store(idle);
        Report(start);
      }
    }
    idle_seconds_.store(idle);
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      quit = true;
    }
    todo_cv.notify_all();
    for (auto& t : helpers) t.join();
  }

  // ---- owner + traversal threads -------------------------------------------------------------------------------

  // `params_.traversers` threads descend concurrently (virtual loss, child creation and leaf claims are atomic) and
  // build their batches' positions; the network runs on a GPU thread per traversal thread; this thread (the owner) is
  // the only one that writes values and visits: it applies each batch (results and queued backups) as one unit, in
  // arrival order. Each traversal thread keeps up to `params_.pipeline` batches in flight: with 2 it gathers the next
  // batch while the previous one is on the GPU or waiting for the owner.
  // ---- self-applying traversal threads (LazySelfApply) ----------------------------------------------------------
  // Each thread has two batches: while the GPU computes one, the thread applies the one before it (under
  // `apply_mutex_`: Apply, links and backups as the owner would do them) and descends and builds the next.
  void RunSelfApply(Clock::time_point start, size_t root_moves) {
    const int count = std::max(1, params_.traversers);
    struct Batch {
      std::vector<Pending> pending;
      std::vector<Deferred> deferred;
      size_t used = 0, deferred_used = 0;
      double macs = 0;
      int64_t values = 0, expansions = 0, hits = 0;
      std::unique_ptr<BackendComputation> computation;
      bool active = false;
    };
    done_.store(false);
    inflight_macs_ = 0;
    std::atomic<int> running{count};
    auto apply = [&](Batch& b) {  // waits for the batch's network result, then applies it
      const auto t_network = Clock::now();
      if (b.computation) {
        if (b.computation->UsedBatchSize() > 0) b.computation->Wait();
        b.computation.reset();
      }
      AddAtomic(network_seconds_, Since(t_network));
      for (size_t i = 0; i < b.used; ++i)
        if (b.pending[i].expand && !b.pending[i].terminal) SortByPolicy(b.pending[i]);
      const auto t_apply = Clock::now();
      {
        std::lock_guard<std::mutex> lock(apply_mutex_);
        for (size_t i = 0; i < b.used; ++i) Apply(b.pending[i]);
        for (size_t i = 0; i < b.deferred_used; ++i) {
          Deferred& d = b.deferred[i];
          if (d.node >= 0) {
            ResolveLink(d.node, d.path, d.target, d.times);
          } else {
            Finish(d.path.data(), d.path.size(), d.value, true, d.times);
          }
        }
      }
      AddAtomic(apply_seconds_, Since(t_apply));
      AddAtomic(macs_, b.macs);
      values_.fetch_add(b.values, kRelaxed);
      expansions_.fetch_add(b.expansions, kRelaxed);
      hits_.fetch_add(b.hits, kRelaxed);
      b.active = false;
    };
    auto gather = [&](Batch& b, std::vector<int32_t>& path, std::vector<Level>& levels) {  // descend, build, launch
      const auto t_gather = Clock::now();
      b.used = b.deferred_used = 0;
      b.active = false;
      const bool budget_left =
          params_.mac_budget > 0
              ? macs_.load(kRelaxed) + inflight_macs_.load(kRelaxed) < params_.mac_budget
              : !(nodes_limit_ > 0 && !infinite_ && RootVisits() >= static_cast<uint64_t>(nodes_limit_));
      if (budget_left) {
        const uint32_t m =
            nodes_[0].state.load(kAcquire) == State::kExpanded ? static_cast<uint32_t>(params_.batch) : 1;
        path.assign(1, 0);
        Bump(stats_[0].nv, uint64_t{m});
        Descend(0, 0, m, path, 0, levels, b.pending, b.used, b.deferred, b.deferred_used);
      }
      AddAtomic(descent_seconds_, Since(t_gather));
      if (b.used == 0 && b.deferred_used == 0) return;
      b.active = true;
      b.macs = 0;
      b.values = b.expansions = b.hits = 0;
      batches_.fetch_add(1, kRelaxed);
      batch_requests_.fetch_add(static_cast<int64_t>(b.used), kRelaxed);
      batch_deferred_.fetch_add(static_cast<int64_t>(b.deferred_used), kRelaxed);
      if (b.used == 0) return;
      const auto t_prepare = Clock::now();
      b.computation = backend_->CreateComputation();
      for (size_t i = 0; i < b.used; ++i)
        PrepareStored(b.pending[i], b.computation.get(), b.macs, b.values, b.expansions, b.hits, true);
      if (b.computation->UsedBatchSize() > 0) b.computation->ComputeAsync();
      for (size_t i = 0; i < b.used; ++i) CheckTerminal(b.pending[i], b.macs, b.values, b.hits);
      AddAtomic(position_seconds_, Since(t_prepare));
    };
    auto worker = [&]() {
      Batch ring[2];
      for (auto& b : ring) b.pending.reserve(params_.batch);  // the backend writes into the entries: no growth
      std::vector<int32_t> path;
      std::vector<Level> levels;
      int cur = 0;
      while (true) {
        if (done_.load(kRelaxed) || Finished(start, root_moves)) {
          done_.store(true);
          break;
        }
        Batch& next = ring[cur];
        Batch& prev = ring[1 - cur];  // launched one round earlier: computed while `next` was descended
        gather(next, path, levels);
        if (prev.active) {
          apply(prev);
        } else if (!next.active) {
          std::this_thread::yield();
        }
        cur = 1 - cur;
      }
      if (ring[1 - cur].active) apply(ring[1 - cur]);  // the older first
      if (ring[cur].active) apply(ring[cur]);
      running.fetch_sub(1);
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < count; ++i) threads.emplace_back(worker);
    double last_info = 0;
    while (running.load() > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      if (Since(start) - last_info > 1.0) {
        last_info = Since(start);
        Report(start);
      }
    }
    for (auto& t : threads) t.join();
  }

  void RunTraversers(Clock::time_point start, size_t root_moves) {
    const int count = std::max(1, params_.traversers);
    const int depth = std::max(1, params_.pipeline);
    enum class SlotState { kFree, kCompute, kApply };
    struct Slot {
      int owner_thread = 0;
      std::vector<Pending> pending;
      std::vector<Deferred> deferred;
      size_t used = 0, deferred_used = 0;
      double macs = 0;
      int64_t values = 0, expansions = 0, hits = 0;
      std::unique_ptr<BackendComputation> computation;
      SlotState state = SlotState::kFree;
    };
    std::vector<Slot> slots(count * depth);
    for (size_t i = 0; i < slots.size(); ++i) {
      slots[i].owner_thread = static_cast<int>(i) / depth;
      slots[i].pending.reserve(params_.batch);  // the backend writes into the entries: no growth
    }
    std::mutex queue_mutex;
    std::condition_variable submit_cv, free_cv, gpu_cv;
    std::vector<int> apply_queue, ready;
    std::vector<std::vector<int>> gpu_queue(count);
    std::vector<bool> gathering_done(count, false);
    int running = count;
    done_.store(false);
    inflight_macs_ = 0;
    // Hands a slot on: to the owner (`kApply`) or to its thread's GPU thread (`kCompute`).
    auto submit = [&](int id, SlotState state) {
      std::lock_guard<std::mutex> lock(queue_mutex);
      slots[id].state = state;
      if (state == SlotState::kApply) {
        apply_queue.push_back(id);
        submit_cv.notify_one();
      } else {
        gpu_queue[slots[id].owner_thread].push_back(id);
        gpu_cv.notify_all();
      }
    };
    auto gpu_thread = [&](int t) {
      while (true) {
        int id;
        {
          std::unique_lock<std::mutex> lock(queue_mutex);
          gpu_cv.wait(lock, [&] { return !gpu_queue[t].empty() || gathering_done[t]; });
          if (gpu_queue[t].empty()) return;
          id = gpu_queue[t].front();
          gpu_queue[t].erase(gpu_queue[t].begin());
        }
        Slot& slot = slots[id];
        const auto t_network = Clock::now();
        if (slot.computation->UsedBatchSize() > 0) slot.computation->Wait();  // started by the traverser, or here
        AddAtomic(network_seconds_, Since(t_network));
        slot.computation.reset();
        for (size_t i = 0; i < slot.used; ++i)
          if (slot.pending[i].expand && !slot.pending[i].terminal) SortByPolicy(slot.pending[i]);
        submit(id, SlotState::kApply);
      }
    };
    auto traverser = [&](int t) {
      PositionHistory history(positions_);
      history.Reserve(history.GetLength() + 256);
      const int base = history.GetLength();
      std::vector<Move> current;
      std::vector<int32_t> path;
      std::vector<Level> levels;
      std::thread gpu;
      if (depth > 1) gpu = std::thread(gpu_thread, t);
      const bool streaming = params_.stream > 0 && overlap_ && depth == 1;
      Stream stream;
      int next = 0;
      while (!done_.load(kRelaxed)) {
        if (Finished(start, root_moves)) {
          done_.store(true);
          break;
        }
        // A free slot of this thread (all in flight: wait for the owner to apply one).
        int id = -1;
        const auto t_blocked = Clock::now();
        {
          std::unique_lock<std::mutex> lock(queue_mutex);
          free_cv.wait(lock, [&] {
            for (int k = 0; k < depth; ++k)
              if (slots[t * depth + (next + k) % depth].state == SlotState::kFree) return true;
            return done_.load(kRelaxed);
          });
          for (int k = 0; k < depth && id < 0; ++k) {
            const int candidate = t * depth + (next + k) % depth;
            if (slots[candidate].state == SlotState::kFree) id = candidate;
          }
        }
        AddAtomic(blocked_seconds_, Since(t_blocked));
        if (id < 0) break;
        next = (id - t * depth + 1) % depth;
        Slot& slot = slots[id];
        const auto t_gather = Clock::now();
        slot.used = slot.deferred_used = 0;
        int collisions = 0;
        if (streaming) {
          stream.Reset(&slot.pending);
          tl_stream_ = &stream;
        }
        if (batch_descent_) {
          const bool budget_left =
              params_.mac_budget > 0 ? macs_.load(kRelaxed) + inflight_macs_.load(kRelaxed) < params_.mac_budget
                                     : !(nodes_limit_ > 0 && !infinite_ &&
                                         RootVisits() >= static_cast<uint64_t>(nodes_limit_));
          if (budget_left) {
            // The root first: its expansion alone, then whole batches.
            const uint32_t m =
                nodes_[0].state.load(kAcquire) == State::kExpanded ? static_cast<uint32_t>(params_.batch) : 1;
            path.assign(1, 0);
            Bump(stats_[0].nv, uint64_t{m});
            Descend(0, 0, m, path, 0, levels, slot.pending, slot.used, slot.deferred, slot.deferred_used);
          }
        }
        for (int visits = 0; !batch_descent_ && visits < params_.batch; ++visits) {
          if (params_.mac_budget > 0 && macs_.load(kRelaxed) + inflight_macs_.load(kRelaxed) >= params_.mac_budget)
            break;
          if (params_.mac_budget <= 0 && nodes_limit_ > 0 && !infinite_ &&
              RootVisits() >= static_cast<uint64_t>(nodes_limit_))
            break;
          const Visit r = Gather(slot.pending, slot.used, path, &slot.deferred, &slot.deferred_used);
          if (r == Visit::kCollision) {
            collisions_.fetch_add(1, kRelaxed);
            if (++collisions > params_.max_collisions) break;
          }
          if (slot.used > 0 && nodes_[0].state.load(kAcquire) != State::kExpanded) break;  // the root first
        }
        if (streaming) {
          tl_stream_ = nullptr;
          StreamFeed(stream, slot.used);
          StreamLaunch(stream);  // the rest
        }
        const auto t_prepare = Clock::now();
        AddAtomic(descent_seconds_, std::chrono::duration<double>(t_prepare - t_gather).count());
        if (slot.used == 0 && slot.deferred_used == 0) {
          std::this_thread::yield();
          continue;
        }
        slot.macs = 0;
        slot.values = slot.expansions = slot.hits = 0;
        batches_.fetch_add(1, kRelaxed);
        batch_requests_.fetch_add(static_cast<int64_t>(slot.used), kRelaxed);
        batch_deferred_.fetch_add(static_cast<int64_t>(slot.deferred_used), kRelaxed);
        if (slot.used == 0) {
          submit(id, SlotState::kApply);
          continue;
        }
        if (streaming) {  // prepared and started during the descent: wait for the parts in order
          slot.macs = stream.macs;
          slot.values = stream.values;
          slot.expansions = stream.expansions;
          slot.hits = stream.hits;
          const auto t_network = Clock::now();
          for (auto& part : stream.parts)
            if (part->UsedBatchSize() > 0) part->Wait();
          stream.parts.clear();
          AddAtomic(network_seconds_, Since(t_network));
          for (size_t i = 0; i < slot.used; ++i)
            if (slot.pending[i].expand && !slot.pending[i].terminal) SortByPolicy(slot.pending[i]);
          submit(id, SlotState::kApply);
          continue;
        }
        slot.computation = backend_->CreateComputation();
        const bool overlap = overlap_;
        for (size_t i = 0; i < slot.used; ++i) {
          if (stored_boards_) {
            PrepareStored(slot.pending[i], slot.computation.get(), slot.macs, slot.values, slot.expansions,
                          slot.hits, overlap);
          } else {
            Prepare(history, base, current, slot.pending[i], slot.computation.get(), slot.macs, slot.values,
                    slot.expansions, slot.hits);
          }
        }
        if (overlap) {
          // The network starts on this batch while its game-over checks run here.
          if (slot.computation->UsedBatchSize() > 0) slot.computation->ComputeAsync();
          const auto t_checks = Clock::now();
          for (size_t i = 0; i < slot.used; ++i)
            CheckTerminal(slot.pending[i], slot.macs, slot.values, slot.hits);
          if (params_.profile) AddAtomic(prof_terminal_, Since(t_checks));
        }
        AddAtomic(position_seconds_, Since(t_prepare));
        if (depth > 1) {
          submit(id, SlotState::kCompute);
          continue;
        }
        const auto t_network = Clock::now();
        if (slot.computation->UsedBatchSize() > 0) {
          if (overlap) {
            slot.computation->Wait();
          } else {
            slot.computation->ComputeBlocking();
          }
        }
        AddAtomic(network_seconds_, Since(t_network));
        slot.computation.reset();
        for (size_t i = 0; i < slot.used; ++i)
          if (slot.pending[i].expand && !slot.pending[i].terminal) SortByPolicy(slot.pending[i]);
        submit(id, SlotState::kApply);
      }
      // Wait until this thread's batches are all applied, then let its GPU thread go.
      {
        std::unique_lock<std::mutex> lock(queue_mutex);
        free_cv.wait(lock, [&] {
          for (int k = 0; k < depth; ++k)
            if (slots[t * depth + k].state != SlotState::kFree) return false;
          return true;
        });
        gathering_done[t] = true;
      }
      gpu_cv.notify_all();
      if (gpu.joinable()) gpu.join();
      std::lock_guard<std::mutex> lock(queue_mutex);
      --running;
      submit_cv.notify_one();
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < count; ++i) threads.emplace_back(traverser, i);
    double last_info = 0, idle = 0;
    while (true) {
      {
        const auto t_wait = Clock::now();
        std::unique_lock<std::mutex> lock(queue_mutex);
        submit_cv.wait_for(lock, std::chrono::milliseconds(20),
                           [&] { return !apply_queue.empty() || running == 0; });
        idle += Since(t_wait);
        if (apply_queue.empty() && running == 0) break;
        ready.swap(apply_queue);
      }
      if (!ready.empty()) {
        const auto t_apply = Clock::now();
        for (int id : ready) {
          Slot& slot = slots[id];
          for (size_t i = 0; i < slot.used; ++i) Apply(slot.pending[i]);
          for (size_t i = 0; i < slot.deferred_used; ++i) {
            Deferred& d = slot.deferred[i];
            if (d.node >= 0) {
              ResolveLink(d.node, d.path, d.target, d.times);
            } else {
              Finish(d.path.data(), d.path.size(), d.value, true, d.times);
            }
          }
          AddAtomic(macs_, slot.macs);
          values_.fetch_add(slot.values, kRelaxed);
          expansions_.fetch_add(slot.expansions, kRelaxed);
          hits_.fetch_add(slot.hits, kRelaxed);
        }
        AddAtomic(apply_seconds_, Since(t_apply));
        {
          std::lock_guard<std::mutex> lock(queue_mutex);
          for (int id : ready) slots[id].state = SlotState::kFree;
        }
        free_cv.notify_all();
        ready.clear();
      } else {
        free_cv.notify_all();  // lets traversal threads see `done_`
      }
      if (Since(start) - last_info > 1.0) {
        last_info = Since(start);
        idle_seconds_.store(idle);
        Report(start);
      }
    }
    idle_seconds_.store(idle);
    for (auto& t : threads) t.join();
  }

  void Run() {
    const auto start = start_;
    start_ = Clock::time_point{};
    nodes_.Clear();
    edges_.Clear();
    boards_.Clear();
    full_.store(false);
    macs_ = 0;
    network_seconds_ = descent_seconds_ = position_seconds_ = apply_seconds_ = 0;
    prof_replay_ = prof_terminal_ = prof_movegen_ = prof_encode_value_ = prof_encode_expand_ = 0;
    values_ = expansions_ = terminals_ = hits_ = collisions_ = links_ = 0;
    idle_seconds_ = 0;
    batches_ = batch_requests_ = batch_deferred_ = revisits_ = 0;
    blocked_seconds_ = 0;
    waiting_links_.clear();
    PositionHistory history(positions_);
    const MoveList root_moves = history.Last().GetBoard().GenerateLegalMoves();
    if (root_moves.empty()) {
      Respond(Move(), Move());
      return;
    }
    nodes_.Allocate(1);
    edges_.Allocate(1);  // edge 0: the root's own statistics
    stats_.Construct(0, 1);
    edges_[0].child.store(0);
    nodes_[0].state.store(State::kValued);  // the first visit expands the root
    shared_ = !params_.owner || params_.traversers > 0;
    links_active_ = params_.links && params_.owner && params_.traversers > 0;
    batch_descent_ = params_.batch_descent && links_active_ && params_.seed_weight <= 0;
    stored_boards_ = params_.stored_boards && params_.owner && params_.traversers > 0;
    overlap_ = params_.overlap && stored_boards_;
    if (stored_boards_) {  // the root's position (its expansion publishes it)
      const int64_t slot = boards_.Allocate(1);
      boards_[slot] = positions_.back();
      nodes_[0].board = static_cast<int32_t>(slot);
    }
    if (params_.owner && params_.traversers > 0 && params_.self_apply && overlap_ && batch_descent_) {
      RunSelfApply(start, root_moves.size());
    } else if (params_.owner && params_.traversers > 0) {
      RunTraversers(start, root_moves.size());
    } else if (params_.owner) {
      RunOwner(start, root_moves.size());
    } else {
      RunThreaded(start, root_moves.size());
    }
    if (VirtualLoss(stats_[0].nv.load()) != 0)  // every visit's virtual loss must be gone once the threads stop
      std::fprintf(stderr, "lazy search: %u virtual losses left at the root\n", VirtualLoss(stats_[0].nv.load()));
    while (infinite_ && !stop_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Report(start);
    // The most visited root move, then its most visited reply.
    auto best_child = [&](int32_t index) -> int {
      const Node& n = nodes_[index];
      if (n.state.load(kAcquire) != State::kExpanded) return -1;
      int best = -1;
      uint32_t visits = 0;
      double q = -1e9;
      for (int k = 0; k < n.count; ++k) {
        const EdgeStats& s = stats_[n.first_edge + k];
        const uint32_t cn = Visits(s.nv.load(kRelaxed));
        if (cn == 0) continue;
        const double cq = -s.w.load(kRelaxed) / (kValueScale * cn);
        if (cn > visits || (cn == visits && cq > q)) {
          visits = cn;
          q = cq;
          best = k;
        }
      }
      return best;
    };
    const int k = best_child(0);
    Move move = k >= 0 ? edges_[nodes_[0].first_edge + k].move : root_moves[0];
    Move ponder;
    if (k >= 0) {
      const int32_t c = edges_[nodes_[0].first_edge + k].child.load(kAcquire);
      const int r = best_child(c);
      if (r >= 0) ponder = edges_[nodes_[c].first_edge + r].move;
    }
    Respond(move, ponder);
  }

  void Respond(Move best, Move ponder) {
    if (responded_.exchange(true)) return;
    if (positions_.back().IsBlackToMove()) {
      best.Flip();
    } else if (!ponder.is_null()) {
      ponder.Flip();
    }
    BestMoveInfo info{best, ponder};
    uci_responder_->OutputBestMove(&info);
  }

  // May run while the threads search: it reads the tree's atomics.
  void Report(Clock::time_point start) {
    if (nodes_.size() == 0) return;
    const uint32_t root_n = RootVisits();
    if (root_n == 0) return;
    ThinkingInfo info;
    const double seconds = std::max(Since(start), 1e-3);
    info.time = static_cast<int64_t>(seconds * 1000);
    info.nodes = root_n;
    info.nps = static_cast<int>(root_n / seconds);
    const float q = std::clamp(static_cast<float>(stats_[0].w.load(kRelaxed) / (kValueScale * root_n)), -0.999f, 0.999f);
    info.score = static_cast<int>(std::lround(90 * std::tan(1.5637541897 * q)));
    bool black = positions_.back().IsBlackToMove();
    int32_t node = 0;
    while (nodes_[node].state.load(kAcquire) == State::kExpanded && info.pv.size() < 40) {
      const Node& n = nodes_[node];
      int best = -1;
      int32_t best_child = -1;
      uint32_t visits = 0;
      for (int k = 0; k < n.count; ++k) {
        const uint32_t cn = Visits(stats_[n.first_edge + k].nv.load(kRelaxed));
        const int32_t child = edges_[n.first_edge + k].child.load(kAcquire);
        if (child >= 0 && cn > visits) {
          visits = cn;
          best = k;
          best_child = child;
        }
      }
      if (best < 0) break;
      Move m = edges_[n.first_edge + best].move;
      if (black) m.Flip();
      info.pv.push_back(m);
      black = !black;
      node = best_child;
    }
    info.depth = static_cast<int>(info.pv.size());
    char comment[600];
    std::snprintf(comment, sizeof(comment),
                  "macs %.0f values %lld expansions %lld terminals %lld network_ms %.0f descent_ms %.1f position_ms %.1f "
                  "apply_ms %.1f hits %lld collisions %lld wait_ms %.1f links %lld batches %lld requests %lld "
                  "deferred %lld blocked_ms %.1f revisits %lld",
                  macs_.load(), static_cast<long long>(values_.load()), static_cast<long long>(expansions_.load()),
                  static_cast<long long>(terminals_.load()), network_seconds_.load() * 1000,
                  descent_seconds_.load() * 1000, position_seconds_.load() * 1000, apply_seconds_.load() * 1000,
                  static_cast<long long>(hits_.load()), static_cast<long long>(collisions_.load()),
                  idle_seconds_.load() * 1000, static_cast<long long>(links_.load()),
                  static_cast<long long>(batches_.load()), static_cast<long long>(batch_requests_.load()),
                  static_cast<long long>(batch_deferred_.load()), blocked_seconds_.load() * 1000,
                  static_cast<long long>(revisits_.load()));
    info.comment = comment;
    if (params_.profile) {
      char extra[200];
      std::snprintf(extra, sizeof(extra),
                    " prof_replay_ms %.1f prof_terminal_ms %.1f prof_movegen_ms %.1f prof_encode_value_ms %.1f "
                    "prof_encode_expand_ms %.1f",
                    prof_replay_.load() * 1000, prof_terminal_.load() * 1000, prof_movegen_.load() * 1000,
                    prof_encode_value_.load() * 1000, prof_encode_expand_.load() * 1000);
      info.comment += extra;
    }
    std::vector<ThinkingInfo> infos{info};
    uci_responder_->OutputThinkingInfo(&infos);
  }

  const OptionsDict* options_;
  Params params_;
  std::vector<Position> positions_;
  Clock::time_point start_{};
  std::thread thread_;
  std::atomic<bool> stop_{false}, responded_{false};
  int64_t nodes_limit_ = 0;
  double movetime_ = 0;
  bool infinite_ = false;

  Arena<Node> nodes_;
  Arena<Edge> edges_;
  Arena<EdgeStats> stats_;  // indexed like edges_ (constructed with them)
  Arena<Position> boards_;  // LazyStoredBoards: the positions of expanded nodes
  std::atomic<bool> done_{false}, full_{false};
  std::mutex tree_mutex_;  // LazyLock only
  std::atomic<double> macs_{0}, inflight_macs_{0}, network_seconds_{0};
  std::atomic<double> descent_seconds_{0}, position_seconds_{0}, apply_seconds_{0};
  std::atomic<double> prof_replay_{0}, prof_terminal_{0}, prof_movegen_{0}, prof_encode_value_{0},
      prof_encode_expand_{0};
  std::atomic<int64_t> values_{0}, expansions_{0}, terminals_{0}, hits_{0}, collisions_{0}, links_{0};
  std::atomic<double> idle_seconds_{0};  // owner: waiting for batches
  std::atomic<int64_t> batches_{0}, batch_requests_{0}, batch_deferred_{0};  // traversal threads: batches sent
  std::atomic<double> blocked_seconds_{0};
  std::atomic<int64_t> revisits_{0};
  std::mutex apply_mutex_;  // LazySelfApply: one thread applies at a time  // free re-visits of valued nodes  // traversal threads: waiting for a free slot
  std::unordered_map<int32_t, std::vector<WaitingLink>> waiting_links_;  // owner thread: links waiting for results
  bool links_active_ = false;
  bool batch_descent_ = false;
  bool stored_boards_ = false;
  bool overlap_ = false;  // LazyOverlap in effect  // LazyStoredBoards in effect (traversal threads)  // LazyBatchDescent in effect (traversal threads with links, no seeded placeholders)  // LazyLinks with an owner and traversal threads (the only mode that links)
  bool shared_ = true;
  // threads share the tree (atomic updates); false: one owner thread
};

class LazyFactory : public SearchFactory {
  std::string_view GetName() const override { return "lazy"; }
  void PopulateParams(OptionsParser* parser) const override { Populate(parser); }
  std::unique_ptr<SearchBase> CreateSearch(UciResponder* responder, const OptionsDict* options) const override {
    return std::make_unique<LazySearch>(responder, options);
  }
};

REGISTER_SEARCH(LazyFactory)

}  // namespace
}  // namespace lczero
