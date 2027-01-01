// DRAFT - NOT POSTED
// Host CPU reference for the INT4 16x16x32 tile. Compiles with g++.
// This is the answer key for the HIP wrapper; it does not call the builtin.
#include <cstdio>
#include <vector>

static constexpr int TILE_M = 16;
static constexpr int TILE_N = 16;
static constexpr int TILE_K = 32;

static int decode_iu4(int nibble, bool signed_op) {
    int n = nibble & 0xF;
    if (signed_op && n >= 8) {
        return n - 16;
    }
    return n;
}

static int constant_fill_expected(int a, int b, int c0, bool sa, bool sb) {
    return TILE_K * decode_iu4(a, sa) * decode_iu4(b, sb) + c0;
}

static int gemm_cell(int a_nibble, int b_nibble, int c0, bool sa, bool sb) {
    int acc = c0;
    const int a = decode_iu4(a_nibble, sa);
    const int b = decode_iu4(b_nibble, sb);
    for (int k = 0; k < TILE_K; ++k) {
        acc += a * b;
    }
    return acc;
}

struct Case {
    int a, b, c0;
    bool sa, sb;
    int expected;
    const char* label;
};

int main() {
    const Case cases[] = {
        {1, 1, 0, false, false, 32, "(1,1,0) unsigned"},
        {3, 2, 0, false, false, 192, "(3,2,0) unsigned"},
        {15, 15, 0, false, false, 7200, "(15,15,0) unsigned"},
        {0, 5, 0, false, false, 0, "(0,5,0) unsigned"},
        {2, 3, 7, false, false, 199, "(2,3,C0=7) unsigned"},
        {0xF, 0xF, 0, true, true, 32, "signed 0xF x 0xF"},
        {0xF, 15, 0, true, false, -480, "signA=1 signB=0"},
    };
    int fails = 0;
    for (const Case& c : cases) {
        const int got = constant_fill_expected(c.a, c.b, c.c0, c.sa, c.sb);
        const int gemm = gemm_cell(c.a, c.b, c.c0, c.sa, c.sb);
        if (got != c.expected || gemm != c.expected) {
            std::printf("FAIL %s got=%d gemm=%d expected=%d\n",
                        c.label, got, gemm, c.expected);
            fails += 1;
        } else {
            std::printf("PASS %s value=%d\n", c.label, got);
        }
    }
    // Pack/unpack: two nibbles per byte, low nibble first.
    const int lo = 0xA;
    const int hi = 0x5;
    const int packed = (lo & 0xF) | ((hi & 0xF) << 4);
    if ((packed & 0xF) != lo || ((packed >> 4) & 0xF) != hi) {
        std::printf("FAIL pack/unpack\n");
        fails += 1;
    } else {
        std::printf("PASS pack/unpack\n");
    }
    if (fails) {
        return 1;
    }
    std::printf("CPU INT4 reference: all cases exact\n");
    return 0;
}
