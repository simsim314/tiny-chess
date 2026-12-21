// The network's weights, read from the raw arrays in net/ (written by training/export_net.py).
//
//   feature transformer  bias[1024] + one row of 1024 per active feature: threats and pawn pairs (int8 rows),
//                        HalfKAv2_hm piece-square rows (int16); plus 8 PSQT values per row (one per bucket)
//   layer stacks         8 buckets (by piece count) x {quiet: Stockfish 19's own, violent: ours}:
//                        1024 -> 32 (fc0) -> 64 (squared + linear) -> 32 (fc1) -> 128 -> 1 (fc2)
//   move head            descriptor (128 stack activations + 64-wide projection of the transformed features)
//                        plus per-move embeddings -> 6 -> 1, one head per (bucket, violent)
// All of it is plain data: no chess code here (the CUDA file includes it too).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace net {

constexpr int L1 = 1024, HALF = 512, NB = 8, DESC = 192, ADIM = 64, K2 = 6, NHEAD = 16;
constexpr int ROWS_I8 = 59808 + 4560, ROWS_PSQ = 22528, ROWS = ROWS_I8 + ROWS_PSQ;
constexpr int MAXF = 416;                       // active rows per view: 32 + 256 + 128
constexpr float IN_OFFSET = 285.2706341467852f, IN_SCALING = 295.6539508488627f;

struct Stack {                                  // one bucket, SF19 layout
    int32_t b0[32];  int8_t w0[32][L1];
    int32_t b1[32];  int8_t w1[32][64];
    int32_t b2;      int8_t w2[128];
};

struct MoveHead {
    int8_t wa[L1][ADIM];                        // /64
    float ba[ADIM];
    float e_from[384][DESC], e_to[384][DESC], e_cap[384][DESC], e_promo[5][DESC], e_cvio[2][DESC];
    int8_t w1[NHEAD][DESC][K2];                 // /64
    float b1[NHEAD][K2], w2[NHEAD][K2], b2[NHEAD];
};

struct Weights {
    std::vector<int16_t> bias;                  // [L1]
    std::vector<int8_t> ti8;                    // [ROWS_I8][L1]
    std::vector<int16_t> tpsq;                  // [ROWS_PSQ][L1]
    std::vector<int32_t> psqt;                  // [ROWS][8]
    Stack stacks[2][NB];                        // [0] quiet (SF19), [1] violent
    MoveHead head;

    template <class T> static void read(const std::string& path, T* dst, size_t n) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "net: cannot open %s\n", path.c_str()); exit(1); }
        if (fread(dst, sizeof(T), n, f) != n || fgetc(f) != EOF) {
            fprintf(stderr, "net: %s has the wrong size\n", path.c_str()); exit(1);
        }
        fclose(f);
    }
    static void read_stacks(const std::string& path, Stack* s) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "net: cannot open %s\n", path.c_str()); exit(1); }
        bool ok = true;
        for (int b = 0; b < NB; ++b) {
            ok &= fread(s[b].b0, 4, 32, f) == 32 && fread(s[b].w0, 1, 32 * L1, f) == 32 * L1;
            ok &= fread(s[b].b1, 4, 32, f) == 32 && fread(s[b].w1, 1, 32 * 64, f) == 32 * 64;
            ok &= fread(&s[b].b2, 4, 1, f) == 1 && fread(s[b].w2, 1, 128, f) == 128;
        }
        if (!ok || fgetc(f) != EOF) { fprintf(stderr, "net: %s has the wrong size\n", path.c_str()); exit(1); }
        fclose(f);
    }
    void load(const std::string& dir) {
        bias.resize(L1); ti8.resize((size_t)ROWS_I8 * L1); tpsq.resize((size_t)ROWS_PSQ * L1);
        psqt.resize((size_t)ROWS * 8);
        read(dir + "/ft_bias.i16", bias.data(), bias.size());
        read(dir + "/ft_i8.i8", ti8.data(), ti8.size());
        read(dir + "/ft_psq.i16", tpsq.data(), tpsq.size());
        read(dir + "/psqt.i32", psqt.data(), psqt.size());
        read_stacks(dir + "/stacks_quiet.bin", stacks[0]);
        read_stacks(dir + "/stacks_violent.bin", stacks[1]);
        read(dir + "/move_head.bin", (char*)&head, sizeof(head));
    }
};

}  // namespace net
