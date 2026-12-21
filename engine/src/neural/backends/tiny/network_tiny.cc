// lc0 backend running the tiny-chess network (TopExpertsWithMoves, ~1.6M parameters) on the GPU, so that lc0's
// own search (classic MCTS by default) plays with it instead of a Leela network.
//
// The tiny network has no policy head: it gives V (the side to move's win probability) and, for every legal
// move, Q (the mover's win probability after the move). lc0 gets:
//   q = 2 V - 1, d = 0, m = 0 (no WDL, no moves-left head)
//   p = softmax(logit(Q) / policy_temp) over the legal moves; the network scores only queen promotions, so an
//       underpromotion gets the queen's weight times `underpromotion`.
//
//   lc0 --backend=tiny --weights=elo-1305-games-255456.pt --backend-opts=policy_temp=0.3
//
// Backend options: policy_temp (0.3), underpromotion (1e-3), max_batch (1024 boards), gpu (0), check (false:
// also run the slow reference encoder on every position and stop on any difference), leaf_mix (0: the position's
// value is (1 - leaf_mix) V + leaf_mix max(move values), a one-ply search the network already paid for).
// Every evaluation also returns each legal move's value (EvalResultPtr::mq) for searches that use it.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "encode.hpp"
#include "evaluator.hpp"
#include "net.hpp"
#include "neural/backend.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "utils/exception.h"
#include "utils/optionsdict.h"

namespace lczero {
namespace {

float Logit(float p) {
  p = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
  return std::log(p / (1.0f - p));
}

// One batch, encoded as positions are added: lc0's spans (history, legal moves) are only valid during
// AddInput.
struct Batch {
  std::vector<uint8_t> tokens;           // 65 per board
  std::vector<hybrid::MoveDiff> diffs;   // every scored move of every board (or, with `coded`, `codes`)
  std::vector<uint16_t> codes;           // coded: every scored move as a MoveCode, decoded on the GPU
  bool coded = false;
  size_t moves() const { return coded ? codes.size() : diffs.size(); }
  std::vector<float> v, q;  // the network's outputs (boards, moves), kept while a call is in flight
  std::vector<size_t> offset;            // per board: its first diff
  std::vector<int> slots;                // per board, per lc0 legal move: the scored move (-1 - i: underpromotion)
  std::vector<size_t> slot_offset;       // per board: its first slot
  std::vector<EvalResultPtr> results;
};

// Reference encoder: FEN -> chess.hpp -> hybrid::encode (the tiny-chess engine's own code). Slow; kept to check
// EncodeDirect.
void EncodeFen(const EvalPosition& ep, Batch& batch) {
  const int b = static_cast<int>(batch.results.size());
  const Position& last = ep.pos.back();
  const bool black = last.IsBlackToMove();
  chess::Board board(PositionToFen(last));
  batch.tokens.resize(batch.tokens.size() + hybrid::POSITION_WIDTH);
  uint8_t* t = batch.tokens.data() + static_cast<size_t>(b) * hybrid::POSITION_WIDTH;
  hybrid::encode(board, t, hybrid::EpMode::Legal);
  chess::Movelist moves;
  hybrid::playable_moves(board, moves);
  batch.offset.push_back(batch.diffs.size());
  std::unordered_map<std::string, int> index;
  uint8_t child[hybrid::POSITION_WIDTH], touched[16];
  for (int i = 0; i < moves.size(); ++i) {
    const chess::Move move = moves[i];
    index[chess::uci::moveToUci(move)] = i;
    int count = 0;
    hybrid::child_tokens(t, board, move, child, touched, count);
    hybrid::MoveDiff d;
    if (!hybrid::move_diff_at(t, child, touched, count, b, d)) {
      throw Exception("tiny backend: move changes too many squares");
    }
    batch.diffs.push_back(d);
  }
  std::vector<int> s(ep.legal_moves.size());
  for (size_t k = 0; k < ep.legal_moves.size(); ++k) {
    Move m = ep.legal_moves[k];
    if (black) m.Flip();
    std::string uci = m.ToString(false);
    auto it = index.find(uci);
    if (it != index.end()) {
      s[k] = it->second;
      continue;
    }
    if (m.is_promotion()) {  // underpromotion: the queen's slot, marked
      uci.back() = 'q';
      it = index.find(uci);
      if (it != index.end()) {
        s[k] = -1 - it->second;
        continue;
      }
    }
    throw Exception("tiny backend: legal move " + uci + " not found in " + PositionToFen(last));
  }
  batch.slot_offset.push_back(batch.slots.size());
  batch.slots.insert(batch.slots.end(), s.begin(), s.end());
}


// Fast encoder: straight from lc0's board and legal moves, with the same tokens and move diffs as EncodeFen
// (hybrid::encode in EpMode::Legal and hybrid::child_tokens).
// The 65 tokens of a position (hybrid::encode in EpMode::Legal). `legal` may be empty: the legal moves are then
// generated only when an en-passant capture is possible. Returns the marked en-passant square or -1.
int EncodeTokens(const Position& last, std::span<const Move> legal, uint8_t* t) {
  const ChessBoard& board = last.GetBoard();
  const bool black = last.IsBlackToMove();
  auto abs = [black](int sq) { return black ? sq ^ 56 : sq; };  // lc0 squares are the mover's view
  std::memset(t, 0, hybrid::POSITION_WIDTH);
  // Pieces: tokens 1-6 white pawn..king, 7-12 black.
  const uint8_t us = black ? 6 : 0, them = black ? 0 : 6;
  auto put = [&](BitBoard set, uint8_t type) {  // type 1..6
    for (Square sq : set) {
      const bool mine = board.ours().get(sq);
      t[abs(sq.as_idx())] = static_cast<uint8_t>(type + (mine ? us : them));
    }
  };
  put(board.pawns(), 1);
  put(board.knights(), 2);
  put(board.bishops(), 3);
  put(board.rooks(), 4);
  put(board.queens(), 5);
  put(board.kings(), 6);
  MoveList generated;
  if (legal.empty() && board.en_passant().as_int() != 0) {
    generated = board.GenerateLegalMoves();
    legal = generated;
  }
  // En passant: marked only when the capture is legal (as python-chess and chess.hpp do).
  int ep_square = -1;
  for (const Move& m : legal) {
    if (m.is_en_passant()) {
      ep_square = abs(m.to().as_idx());
      break;
    }
  }
  if (ep_square >= 0 && t[ep_square] == hybrid::EMPTY) t[ep_square] = hybrid::EP_TOKEN;
  const auto& c = board.castlings();
  const bool white_00 = black ? c.they_can_00() : c.we_can_00();
  const bool white_000 = black ? c.they_can_000() : c.we_can_000();
  const bool black_00 = black ? c.we_can_00() : c.they_can_00();
  const bool black_000 = black ? c.we_can_000() : c.they_can_000();
  if (white_00) t[7] = hybrid::WHITE_CASTLING_ROOK;
  if (white_000) t[0] = hybrid::WHITE_CASTLING_ROOK;
  if (black_00) t[63] = hybrid::BLACK_CASTLING_ROOK;
  if (black_000) t[56] = hybrid::BLACK_CASTLING_ROOK;
  t[64] = black ? 1 : 0;
  return ep_square;
}

void EncodeDirect(const EvalPosition& ep, Batch& batch) {
  const int b = static_cast<int>(batch.results.size());
  const Position& last = ep.pos.back();
  const bool black = last.IsBlackToMove();
  auto abs = [black](int sq) { return black ? sq ^ 56 : sq; };
  MoveList generated;
  std::span<const Move> legal = ep.legal_moves;
  if (legal.empty()) {
    generated = last.GetBoard().GenerateLegalMoves();
    legal = generated;
  }
  batch.tokens.resize(batch.tokens.size() + hybrid::POSITION_WIDTH);
  uint8_t* t = batch.tokens.data() + static_cast<size_t>(b) * hybrid::POSITION_WIDTH;
  const int ep_square = EncodeTokens(last, legal, t);

  batch.offset.push_back(batch.moves());
  if (batch.coded) {  // the moves as MoveCodes: lc0's squares are already in the mover frame
    const size_t slot0 = batch.slots.size(), s_size = ep.legal_moves.size();
    batch.slot_offset.push_back(slot0);
    batch.slots.resize(slot0 + s_size, 0);
    int* s = batch.slots.data() + slot0;
    int scored = 0;
    for (size_t k = 0; k < legal.size(); ++k) {
      const Move m = legal[k];
      if (m.is_promotion() && m.promotion() != kQueen) continue;
      const hybrid::MoveKind kind = m.is_castling()     ? hybrid::MOVE_CASTLING
                                    : m.is_en_passant() ? hybrid::MOVE_EN_PASSANT
                                    : m.is_promotion()  ? hybrid::MOVE_QUEEN_PROMOTION
                                                        : hybrid::MOVE_PLAIN;
      batch.codes.push_back(hybrid::move_code(m.from().as_idx(), m.to().as_idx(), kind));
      if (k < s_size) s[k] = scored;
      ++scored;
    }
    for (size_t k = 0; k < legal.size() && k < s_size; ++k) {  // underpromotions: the queen promotion, marked
      const Move m = legal[k];
      if (!m.is_promotion() || m.promotion() == kQueen) continue;
      int found = -1, i = 0;
      for (size_t j = 0; j < legal.size(); ++j) {
        const Move q = legal[j];
        if (q.is_promotion() && q.promotion() != kQueen) continue;
        if (q.is_promotion() && q.from() == m.from() && q.to() == m.to()) {
          found = i;
          break;
        }
        ++i;
      }
      if (found < 0) throw Exception("tiny backend: no queen promotion for an underpromotion");
      s[k] = -1 - found;
    }
    return;
  }
  const bool white = !black;
  const uint8_t king = white ? 6 : 12, rook = white ? 4 : 10, queen = white ? 5 : 11;
  const int back = white ? 0 : 56;
  const size_t slot0 = batch.slots.size(), s_size = ep.legal_moves.size();
  batch.slot_offset.push_back(slot0);
  batch.slots.resize(slot0 + s_size, 0);
  int* s = batch.slots.data() + slot0;
  int under[256];  // legal-move indices of underpromotions
  int under_count = 0;
  uint8_t child[hybrid::POSITION_WIDTH], touched[16];
  int scored = 0;
  for (size_t k = 0; k < legal.size(); ++k) {
    const Move m = legal[k];
    if (m.is_promotion() && m.promotion() != kQueen) {
      under[under_count++] = static_cast<int>(k);
      continue;
    }
    const int from = abs(m.from().as_idx()), to = abs(m.to().as_idx());
    std::memcpy(child, t, hybrid::POSITION_WIDTH);
    int count = 0;
    auto touch = [&](int square, uint8_t token) {
      child[square] = token;
      touched[count++] = static_cast<uint8_t>(square);
    };
    if (ep_square >= 0 && t[ep_square] == hybrid::EP_TOKEN) touch(ep_square, hybrid::EMPTY);
    uint8_t piece = t[from];
    if (piece == hybrid::WHITE_CASTLING_ROOK) piece = 4;
    else if (piece == hybrid::BLACK_CASTLING_ROOK) piece = 10;
    auto lose_rights = [&] {
      for (const int corner : {back, back + 7})
        if (child[corner] == (white ? hybrid::WHITE_CASTLING_ROOK : hybrid::BLACK_CASTLING_ROOK))
          touch(corner, rook);
    };
    if (m.is_castling()) {  // king "takes" its rook
      const bool king_side = to > from;
      touch(from, hybrid::EMPTY);
      touch(to, hybrid::EMPTY);
      touch(back + (king_side ? 6 : 2), king);
      touch(back + (king_side ? 5 : 3), rook);
      lose_rights();
    } else if (m.is_en_passant()) {
      touch(from, hybrid::EMPTY);
      touch(to, piece);
      touch(white ? to - 8 : to + 8, hybrid::EMPTY);
    } else if (m.is_promotion()) {
      touch(from, hybrid::EMPTY);
      touch(to, queen);
    } else {
      touch(from, hybrid::EMPTY);
      touch(to, piece);
      if (piece == king) lose_rights();
      else if ((piece == 1 || piece == 7) && (from ^ to) == 16) touch((from + to) / 2, hybrid::EP_TOKEN);
    }
    child[64] = white ? 1 : 0;
    hybrid::MoveDiff d;
    if (!hybrid::move_diff_at(t, child, touched, count, b, d)) {
      throw Exception("tiny backend: move changes too many squares");
    }
    batch.diffs.push_back(d);
    if (k < s_size) s[k] = scored;
    ++scored;
  }
  for (int u = 0; u < under_count; ++u) {  // the queen promotion on the same squares, marked
    const int k = under[u];
    if (static_cast<size_t>(k) >= s_size) continue;
    const Move m = legal[k];
    int found = -1, i = 0;
    for (size_t j = 0; j < legal.size(); ++j) {
      const Move q = legal[j];
      if (q.is_promotion() && q.promotion() != kQueen) continue;
      if (q.is_promotion() && q.from() == m.from() && q.to() == m.to()) {
        found = i;
        break;
      }
      ++i;
    }
    if (found < 0) throw Exception("tiny backend: no queen promotion for an underpromotion");
    s[k] = -1 - found;
  }
}

// Both encoders on one position; throws if they differ (backend option check=true).
void CheckEncoders(const EvalPosition& ep) {
  Batch a, b;
  EncodeDirect(ep, a);
  EncodeFen(ep, b);
  const std::string fen = PositionToFen(ep.pos.back());
  if (a.tokens != b.tokens) throw Exception("tiny backend check: tokens differ in " + fen);
  if (a.slots.size() != b.slots.size()) throw Exception("tiny backend check: move counts differ in " + fen);
  for (size_t k = 0; k < a.slots.size(); ++k) {
    const int ia = a.slots[k], ib = b.slots[k];
    if ((ia < 0) != (ib < 0)) throw Exception("tiny backend check: underpromotion mark differs in " + fen);
    const auto& da = a.diffs[ia < 0 ? -1 - ia : ia];
    const auto& db = b.diffs[ib < 0 ? -1 - ib : ib];
    if (da.count != db.count || std::memcmp(da.square, db.square, da.count) ||
        std::memcmp(da.before, db.before, da.count) || std::memcmp(da.after, db.after, da.count)) {
      throw Exception("tiny backend check: move diff differs in " + fen + " move " +
                      std::to_string(k));
    }
  }
}

class TinyBackend;

class TinyComputation : public BackendComputation {
 public:
  TinyComputation(TinyBackend* backend, bool check, bool coded) : backend_(backend), check_(check) {
    batch_.coded = coded && !check;  // check mode compares the CPU encoders: MoveDiffs
    batch_.codes.reserve(1024);
    batch_.tokens.reserve(128 * hybrid::POSITION_WIDTH);
    batch_.diffs.reserve(1024);
    batch_.slots.reserve(1024);
    batch_.offset.reserve(128);
    batch_.slot_offset.reserve(128);
    batch_.results.reserve(128);
    value_tokens_.reserve(128 * hybrid::POSITION_WIDTH);
    value_results_.reserve(128);
  }
  size_t UsedBatchSize() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return batch_.results.size() + value_results_.size();
  }
  // Search threads add positions concurrently: each is encoded alone, then appended under the lock.
  AddInputResult AddInput(const EvalPosition& pos, EvalResultPtr result) override {
    if (pos.legal_moves.empty() && result.p.empty() && result.mq.empty()) {
      // Value only (no policy, no move values): the trunk alone, about a quarter of an expansion.
      uint8_t t[hybrid::POSITION_WIDTH];
      EncodeTokens(pos.pos.back(), {}, t);
      std::lock_guard<std::mutex> lock(mutex_);
      value_tokens_.insert(value_tokens_.end(), t, t + hybrid::POSITION_WIDTH);
      value_results_.push_back(result);
      return ENQUEUED_FOR_EVAL;
    }
    if (check_) CheckEncoders(pos);
    // Encoded straight into the batch (a computation is filled by one search thread: the lock is uncontended).
    std::lock_guard<std::mutex> lock(mutex_);
    EncodeDirect(pos, batch_);
    batch_.results.push_back(result);
    return ENQUEUED_FOR_EVAL;
  }
  void ComputeBlocking() override;
  void ComputeAsync() override;
  void Wait() override;

 private:
  TinyBackend* backend_;
  bool check_;
  int handle_ = -1;           // the call in flight (ComputeAsync), or -1
  bool values_only_ = false;  // that call has no expansions
  bool done_ = false;
  mutable std::mutex mutex_;
  Batch batch_;
  std::vector<uint8_t> value_tokens_;
  std::vector<EvalResultPtr> value_results_;
};

class TinyBackend : public Backend {
 public:
  TinyBackend(const OptionsDict& options) {
    const std::string path = options.Get<std::string>(SharedBackendParams::kWeightsId);
    OptionsDict opts;
    opts.AddSubdictFromString(options.Get<std::string>(SharedBackendParams::kBackendOptionsId));
    policy_temp_ = opts.GetOrDefault<float>("policy_temp", 0.3f);
    underpromotion_ = opts.GetOrDefault<float>("underpromotion", 1e-3f);
    max_batch_ = opts.GetOrDefault<int>("max_batch", 1024);
    check_ = opts.GetOrDefault<bool>("check", false);
    leaf_mix_ = opts.GetOrDefault<float>("leaf_mix", 0.0f);
    const char* codes = std::getenv("TINY_CODES");  // moves decoded on the GPU (default); TINY_CODES=0: CPU diffs
    coded_ = !(codes && std::string(codes) == "0");
    const int gpu = opts.GetOrDefault<int>("gpu", 0);
    try {
      weights_ = std::make_unique<hybrid::NetWeights>(hybrid::NetWeights::load(path));
      net_ = hybrid::make_cuda_evaluator(*weights_, max_batch_, max_batch_ * 64, gpu);
    } catch (const std::exception& e) {
      throw Exception("tiny backend: cannot load " + path + ": " + e.what());
    }
  }

  BackendAttributes GetAttributes() const override {
    return BackendAttributes{.has_mlh = false,
                             .has_wdl = false,
                             .runs_on_cpu = false,
                             .suggested_num_search_threads = 2,
                             .recommended_batch_size = 256,
                             .maximum_batch_size = max_batch_};
  }

  std::unique_ptr<BackendComputation> CreateComputation() override {
    return std::make_unique<TinyComputation>(this, check_, coded_);
  }

  // Asynchronous calls: Launch* returns a handle (or -1: not possible, then the synchronous call runs at once).
  int LaunchValues(const std::vector<uint8_t>& tokens, int boards) {
    return net_->launch(tokens.data(), boards, nullptr, nullptr, 0, false);
  }
  void FinishValues(int handle, std::vector<EvalResultPtr>& results) {
    const int boards = static_cast<int>(results.size());
    std::vector<float> v(boards);
    net_->finish(handle, boards, 0, v.data(), nullptr);
    PostValues(v, results);
  }
  // The expansion batch's final offsets, then the call (outputs into batch.v and batch.q).
  int LaunchExpand(Batch& batch) {
    FinalizeExpand(batch);
    if (!batch.coded) return -1;
    const std::vector<int> first(batch.offset.begin(), batch.offset.end());
    return net_->launch(batch.tokens.data(), static_cast<int>(batch.results.size()), first.data(),
                        batch.codes.data(), static_cast<int>(batch.codes.size()), true);
  }
  void FinishExpand(int handle, Batch& batch) {
    net_->finish(handle, static_cast<int>(batch.results.size()), static_cast<int>(batch.moves()), batch.v.data(),
                 batch.q.data());
    PostExpand(batch);
  }

  void EvaluateValues(const std::vector<uint8_t>& tokens, std::vector<EvalResultPtr>& results) {
    const int boards = static_cast<int>(results.size());
    if (boards == 0) return;
    std::vector<float> v(boards);
    net_->evaluate(tokens.data(), boards, v.data());  // thread-safe: each call takes its own stream
    PostValues(v, results);
  }
  void PostValues(const std::vector<float>& v, std::vector<EvalResultPtr>& results) {
    const int boards = static_cast<int>(results.size());
    for (int b = 0; b < boards; ++b) {
      if (results[b].q) *results[b].q = 2.0f * v[b] - 1.0f;
      if (results[b].d) *results[b].d = 0.0f;
      if (results[b].m) *results[b].m = 0.0f;
    }
  }

  void FinalizeExpand(Batch& batch) {
    batch.offset.push_back(batch.moves());
    batch.slot_offset.push_back(batch.slots.size());
    batch.v.assign(batch.results.size(), 0.f);
    batch.q.assign(batch.moves(), 0.f);
  }
  void Evaluate(Batch& batch) {
    const int boards = static_cast<int>(batch.results.size());
    if (boards == 0) return;
    FinalizeExpand(batch);
    RunExpand(batch);
    PostExpand(batch);
  }
  // The synchronous call on a finalized batch.
  void RunExpand(Batch& batch) {
    const int boards = static_cast<int>(batch.results.size());
    std::vector<float>& v = batch.v;
    std::vector<float>& q = batch.q;
    if (batch.coded) {
      std::vector<int> first(batch.offset.begin(), batch.offset.end());
      if (!net_->expand_codes(batch.tokens.data(), boards, first.data(), batch.codes.data(),
                              static_cast<int>(batch.codes.size()), v.data(), q.data()))
        throw Exception("tiny backend: this GPU path cannot decode moves (set TINY_CODES=0)");
    } else {
      net_->expand(batch.tokens.data(), boards, nullptr, batch.diffs.data(),
                   static_cast<int>(batch.diffs.size()), v.data(), q.data());  // thread-safe, as above
    }
  }
  // Results from batch.v and batch.q: q, the move values and the policy of every board.
  void PostExpand(Batch& batch) {
    const int boards = static_cast<int>(batch.results.size());
    const std::vector<float>& v = batch.v;
    const std::vector<float>& q = batch.q;
    for (int b = 0; b < boards; ++b) {
      EvalResultPtr& r = batch.results[b];
      const std::span<const int> s(batch.slots.data() + batch.slot_offset[b],
                                   batch.slot_offset[b + 1] - batch.slot_offset[b]);
      const float* qb = q.data() + batch.offset[b];
      // Each legal move's value for the side to move, in [-1, 1] (an underpromotion: its queen promotion's,
      // less 0.2).
      float best_move = -1.0f;
      for (size_t k = 0; k < s.size(); ++k) {
        const int i = s[k];
        const float mv = 2.0f * qb[i < 0 ? -1 - i : i] - 1.0f - (i < 0 ? 0.2f : 0.0f);
        if (k < r.mq.size()) r.mq[k] = mv;
        best_move = std::max(best_move, mv);
      }
      float value = 2.0f * v[b] - 1.0f;
      if (leaf_mix_ > 0 && !s.empty()) value = (1 - leaf_mix_) * value + leaf_mix_ * best_move;
      if (r.q) *r.q = value;
      if (r.d) *r.d = 0.0f;
      if (r.m) *r.m = 0.0f;
      if (r.p.empty()) continue;
      float top = -1e9f;
      for (int i : s) top = std::max(top, Logit(qb[i < 0 ? -1 - i : i]));
      float sum = 0;
      for (size_t k = 0; k < s.size(); ++k) {
        const int i = s[k];
        float w = std::exp((Logit(qb[i < 0 ? -1 - i : i]) - top) / policy_temp_);
        if (i < 0) w *= underpromotion_;
        r.p[k] = w;
        sum += w;
      }
      for (size_t k = 0; k < s.size(); ++k) r.p[k] /= sum;
    }
  }

 private:
  std::unique_ptr<hybrid::NetWeights> weights_;
  std::unique_ptr<hybrid::Evaluator> net_;
  std::mutex mutex_;
  float policy_temp_, underpromotion_;
  int max_batch_;
  bool check_ = false;
  bool coded_ = true;  // moves as MoveCodes, decoded on the GPU
  float leaf_mix_ = 0.0f;  // weight of max(move values) in the position's value (a free 1-ply search)
};

void TinyComputation::ComputeBlocking() {
  ComputeAsync();
  Wait();
}

// Starts the network call (one per computation): the value-only boards alone, or appended to the expansions.
void TinyComputation::ComputeAsync() {
  if (done_ || handle_ >= 0) return;
  if (batch_.results.empty()) {
    values_only_ = true;
    if (value_results_.empty() ||
        (handle_ = backend_->LaunchValues(value_tokens_, static_cast<int>(value_results_.size()))) < 0) {
      backend_->EvaluateValues(value_tokens_, value_results_);
      done_ = true;
    }
    return;
  }
  for (size_t b = 0; b < value_results_.size(); ++b) {
    batch_.tokens.insert(batch_.tokens.end(), value_tokens_.begin() + b * hybrid::POSITION_WIDTH,
                         value_tokens_.begin() + (b + 1) * hybrid::POSITION_WIDTH);
    batch_.offset.push_back(batch_.moves());
    batch_.slot_offset.push_back(batch_.slots.size());
    batch_.results.push_back(value_results_[b]);
  }
  if ((handle_ = backend_->LaunchExpand(batch_)) < 0) {
    backend_->RunExpand(batch_);
    backend_->PostExpand(batch_);
    done_ = true;
  }
}

void TinyComputation::Wait() {
  if (!done_ && handle_ < 0) ComputeAsync();
  if (done_) return;
  if (values_only_) {
    backend_->FinishValues(handle_, value_results_);
  } else {
    backend_->FinishExpand(handle_, batch_);
  }
  handle_ = -1;
  done_ = true;
}


class TinyBackendFactory : public BackendFactory {
 public:
  int GetPriority() const override { return -1000; }
  std::string_view GetName() const override { return "tiny"; }
  std::unique_ptr<Backend> Create(const OptionsDict& options) override {
    return std::make_unique<TinyBackend>(options);
  }
};

[[maybe_unused]] static BackendManager::Register reg_tiny(
    std::make_unique<TinyBackendFactory>());

}  // namespace
}  // namespace lczero
