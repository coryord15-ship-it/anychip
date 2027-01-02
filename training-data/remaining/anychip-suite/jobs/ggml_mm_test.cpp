// ggml_mm_test.cpp - battery session 5, #1487 + #1709 harness.
// For each case in a manifest: mul_mat(W_f8e4m3 [K,N], X_f32 [K,M])
// on one ggml backend device (argv[1] = device name, e.g. Vulkan0,
// HIP0, CPU), result written as F32 [N,M] binary.
// Manifest (text): one case per line: name K N M codesfile xfile outfile
// codesfile: N*K uint8 E4M3 codes, row-major [N][K] (gguf order:
// ne0=K contiguous). xfile: M*K float32, row-major [M][K].
// Output: N*M float32 row-major [N][M] (ggml result ne0=N fastest;
// ggml stores result as [N][M] with N contiguous per column m --
// we transpose on write so the file is [M][N] row-major: row m =
// output vector for input row m. See python side: it reads [M][N].)
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>

static std::vector<char> slurp(const char * path, size_t expect) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "no file %s\n", path); exit(2); }
    std::vector<char> buf(expect);
    if (fread(buf.data(), 1, expect, f) != expect) {
        fprintf(stderr, "short read %s\n", path); exit(2);
    }
    fclose(f);
    return buf;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <device> <manifest>\n", argv[0]); return 2; }
    const char * want = argv[1];
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    size_t nd = ggml_backend_dev_count();
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        printf("DEV %s (%s)\n", ggml_backend_dev_name(d),
               ggml_backend_dev_description(d));
        if (!strcmp(ggml_backend_dev_name(d), want))
            backend = ggml_backend_dev_init(d, nullptr);
    }
    if (!backend) { fprintf(stderr, "device %s not found\n", want); return 2; }

    FILE * mf = fopen(argv[2], "r");
    if (!mf) { fprintf(stderr, "no manifest\n"); return 2; }
    char name[256], cf[1024], xf[1024], of[1024];
    long long K, N, M;
    while (fscanf(mf, "%255s %lld %lld %lld %1023s %1023s %1023s",
                  name, &K, &N, &M, cf, xf, of) == 7) {
        auto codes = slurp(cf, (size_t)(N * K));
        auto xdata = slurp(xf, (size_t)(M * K * 4));
        ggml_init_params ip = { 64ull * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, K, N);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        // F8_E4M3 is a scaled type in this tree: plain ggml_mul_mat
        // aborts; the scale goes through ggml_mul_mat_ext.
        ggml_tensor * S = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * R = ggml_mul_mat_ext(ctx, W, X, S, nullptr); // [N, M]
        ggml_gallocr_t galloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, R);
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            fprintf(stderr, "alloc failed %s\n", name); return 3;
        }
        ggml_backend_tensor_set(W, codes.data(), 0, (size_t)(N * K));
        ggml_backend_tensor_set(X, xdata.data(), 0, (size_t)(M * K * 4));
        float one = 1.0f;
        ggml_backend_tensor_set(S, &one, 0, 4);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed %s\n", name); return 3;
        }
        std::vector<float> out((size_t)(N * M));
        ggml_backend_tensor_get(R, out.data(), 0, (size_t)(N * M * 4));
        // R is [N, M] column-major (ne0=N): out[m*N + n]. Write [M][N].
        FILE * o = fopen(of, "wb");
        fwrite(out.data(), 4, (size_t)(N * M), o);
        fclose(o);
        printf("CASE %s done\n", name);
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }
    fclose(mf);
    ggml_backend_free(backend);
    printf("ALLDONE\n");
    return 0;
}
