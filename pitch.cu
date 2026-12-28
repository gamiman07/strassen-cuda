#include <stdio.h>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// 줄 간격(ld)에 따라 cuBLAS 행렬곱 속도가 어떻게 달라지는지 재기
// ld = 한 행에서 다음 행까지의 칸 수. ld > n이면 줄 끝에 빈칸이 생김

const size_t BIG = 16384;
cublasHandle_t cb;
float *A = 0, *B = 0, *C = 0;

// 0~1 사이의 난수로 채우기
__global__ void fill(float* p, size_t cnt, unsigned seed) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    unsigned x = (unsigned)i * 2654435761u + seed;
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;
    p[i] = (x >> 8) / 16777216.0f;
}

double run(int n, int la, int lb, int lc, int repeat) {
    float one = 1, zero = 0;
    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++)
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                    &one, B, lb, A, la, &zero, C, lc);
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start).count() / repeat;
}

struct Case { char name[24]; int la, lb, lc; double best; };

// 모든 경우를 차례로 도는 일을 5바퀴 하고, 경우마다 가장 빠른 값을 씀
// (한 경우를 몰아서 재면 GPU가 뜨거워지는 영향이 한쪽에 쏠림)
void measure(int n, Case* c, int count) {
    int repeat = (int)(100 / (2.0 * n * n * n / 16e9)) + 1;
    if (repeat < 2) repeat = 2;
    for (int i = 0; i < count; i++) c[i].best = 1e30;
    for (int round = 0; round < 5; round++)
        for (int i = 0; i < count; i++) {
            run(n, c[i].la, c[i].lb, c[i].lc, 1);   // 미리 돌리기
            double ms = run(n, c[i].la, c[i].lb, c[i].lc, repeat);
            if (ms < c[i].best) c[i].best = ms;
        }
    for (int i = 0; i < count; i++)
        printf("  %-14s %10.4f ms %6.0f GFLOPS %+6.1f%%\n", c[i].name, c[i].best,
               2.0 * n * n * n / c[i].best / 1e6, (c[0].best / c[i].best - 1) * 100);
    fflush(stdout);
}

int main() {
    cublasCreate(&cb);
    size_t cnt = BIG * BIG;
    if (cudaMalloc(&A, cnt * 4) != cudaSuccess || cudaMalloc(&B, cnt * 4) != cudaSuccess ||
        cudaMalloc(&C, cnt * 4) != cudaSuccess) {
        printf("not enough VRAM (needs 3.3 GB)\n");
        return 1;
    }
    int blocks = (int)((cnt + 255) / 256);
    fill<<<blocks, 256>>>(A, cnt, 1u);
    fill<<<blocks, 256>>>(B, cnt, 777u);
    cudaMemset(C, 0, cnt * 4);

    const int sizes[] = {2560, 3072, 4096, 5120, 12288};
    const int pads[] = {0, 32, 64, 128, 256, 512, 1024};

    for (int n : sizes) {
        int pow2 = 1;
        while (pow2 < n) pow2 *= 2;
        Case c[16];
        int count = 0;
        auto put = [&](const char* label, int la, int lb, int lc) {
            snprintf(c[count].name, sizeof(c[count].name), "%s", label);
            c[count].la = la; c[count].lb = lb; c[count].lc = lc;
            count++;
        };

        // 1. A, B, C의 간격을 함께 늘리기
        printf("n = %d, all three padded\n", n);
        for (int p : pads) {
            char label[24];
            snprintf(label, sizeof(label), "ld = n + %d", p);
            put(label, n + p, n + p, n + p);
        }
        if (pow2 > n + 1024) {
            char label[24];
            snprintf(label, sizeof(label), "ld = %d", pow2);
            put(label, pow2, pow2, pow2);
        }
        if (pow2 < (int)BIG) put("ld = 16384", (int)BIG, (int)BIG, (int)BIG);
        measure(n, c, count);

        // 2. 하나만 늘려서 누구 탓인지 보기
        if (pow2 > n) {
            count = 0;
            printf("n = %d, only one padded to %d\n", n, pow2);
            put("none", n, n, n);
            put("only A", pow2, n, n);
            put("only B", n, pow2, n);
            put("only C", n, n, pow2);
            measure(n, c, count);
        }
    }
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    cudaFree(A); cudaFree(B); cudaFree(C);
    cublasDestroy(cb);
    return 0;
}
