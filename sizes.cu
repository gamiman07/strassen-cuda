#include <stdio.h>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// cuBLAS 행렬곱 속도를 크기별로 재기
//   same : 같은 행렬을 계속 곱함             (작은 크기는 L2에 남아 있어서 유리함)
//   cycle: 매번 다른 자리의 행렬을 곱함       (슈트라센의 중간 결과 S, T, M과 같은 상황)
//   wide : 큰 행렬 속의 조각을 그대로 곱함    (슈트라센이 A, B, C 조각을 바로 쓰는 상황)

const size_t BIG = 16384;    // 자리로 쓸 큰 행렬의 한 변
cublasHandle_t cb;

// 0~1 사이의 난수로 채우기
__global__ void fill(float* p, size_t cnt, unsigned seed) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    unsigned x = (unsigned)i * 2654435761u + seed;
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;
    p[i] = (x >> 8) / 16777216.0f;
}

// i번째 곱셈에 쓸 행렬이 시작하는 위치
size_t place(int mode, size_t n, size_t i) {
    if (mode == 0) return 0;
    if (mode == 1) return i % (BIG * BIG / (n * n)) * n * n;
    size_t side = BIG / n, k = i % (side * side);
    return k / side * n * BIG + k % side * n;
}

double run(int mode, const float* A, const float* B, float* C, int n, int repeat) {
    float one = 1, zero = 0;
    int ld = mode == 2 ? (int)BIG : n;
    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
        size_t o = place(mode, n, i);
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                    &one, B + o, ld, A + o, ld, &zero, C + o, ld);
    }
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start).count() / repeat;
}

int main() {
    cublasCreate(&cb);
    size_t cnt = BIG * BIG;
    float *A = 0, *B = 0, *C = 0;
    if (cudaMalloc(&A, cnt * 4) != cudaSuccess || cudaMalloc(&B, cnt * 4) != cudaSuccess ||
        cudaMalloc(&C, cnt * 4) != cudaSuccess) {
        printf("not enough VRAM (needs 3.3 GB)\n");
        return 1;
    }
    int blocks = (int)((cnt + 255) / 256);
    fill<<<blocks, 256>>>(A, cnt, 1u);
    fill<<<blocks, 256>>>(B, cnt, 777u);
    cudaMemset(C, 0, cnt * 4);

    printf("    n |    same ms GFLOPS |   cycle ms GFLOPS |    wide ms GFLOPS\n");
    for (int n = 512; n <= 8192; n += 512) {
        printf("%5d", n);
        for (int mode = 0; mode < 3; mode++) {
            // 한 번에 약 150ms가 되도록 반복 횟수를 정하고, 세 번 중 가장 빠른 값을 씀
            int repeat = (int)(150 / (2.0 * n * n * n / 16e9)) + 1;
            if (repeat < 4) repeat = 4;
            run(mode, A, B, C, n, repeat);       // 미리 돌리기
            double best = 1e30;
            for (int t = 0; t < 3; t++) {
                double ms = run(mode, A, B, C, n, repeat);
                if (ms < best) best = ms;
            }
            printf(" | %10.4f %6.0f", best, 2.0 * n * n * n / best / 1e6);
        }
        printf("\n");
        fflush(stdout);
    }
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    cudaFree(A); cudaFree(B); cudaFree(C);
    cublasDestroy(cb);
    return 0;
}
