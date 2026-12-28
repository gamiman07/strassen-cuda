#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define P  16        // 블록 안의 스레드 16×16
#define TK 32        // 한 번에 가져오는 k 방향 길이

cublasHandle_t cb;

// i번째 float4를 공유 메모리의 몇 번째 자리에 둘지 정함. W = 스레드 하나가 꺼낼 개수
// 이웃 스레드가 연속된 자리를 읽게 해서 뱅크 충돌을 줄임: [t0 t1 t2 ... | t0 t1 t2 ...]
template <int W>
__device__ __forceinline__ int slot(int i) { return (i % W) * P + i / W; }

// 스레드 하나가 이번 타일에서 맡는 몫을 VRAM에서 레지스터로 읽기
//   ra: A의 4×4칸 (RM = 4이면 앞의 절반 스레드만 맡음),  rb: B의 가로 4칸 RN / 2개
template <int RM, int RN>
__device__ __forceinline__ void load(const float* A, const float* B, int n, int K,
                                     int t, int y0, int x0, float4* ra, float4* rb) {
    if (t < P * RM * TK / 16) {
        const float* pa = A + (y0 + t / (TK / 4) * 4) * n + K + t % (TK / 4) * 4;
        #pragma unroll
        for (int i = 0; i < 4; i++) ra[i] = *(const float4*)(pa + i * n);
    }
    const int W = P * RN / 4;                    // B 타일 한 행에 든 float4 개수
    #pragma unroll
    for (int i = 0; i < RN / 2; i++) {
        int p = t + i * P * P;
        rb[i] = *(const float4*)(B + (K + p / W) * n + x0 + p % W * 4);
    }
}

// 레지스터에 읽어 둔 값을 공유 메모리에 올리기 (A는 뒤집어서)
template <int RM, int RN>
__device__ __forceinline__ void store(float4 (*As)[P * RM / 4], float4 (*Bs)[P * RN / 4],
                                      int t, const float4* ra, const float4* rb) {
    if (t < P * RM * TK / 16) {
        int c = t % (TK / 4) * 4, q = slot<RM / 4>(t / (TK / 4));
        As[c + 0][q] = make_float4(ra[0].x, ra[1].x, ra[2].x, ra[3].x);
        As[c + 1][q] = make_float4(ra[0].y, ra[1].y, ra[2].y, ra[3].y);
        As[c + 2][q] = make_float4(ra[0].z, ra[1].z, ra[2].z, ra[3].z);
        As[c + 3][q] = make_float4(ra[0].w, ra[1].w, ra[2].w, ra[3].w);
    }
    const int W = P * RN / 4;
    #pragma unroll
    for (int i = 0; i < RN / 2; i++) {
        int p = t + i * P * P;
        Bs[p / W][slot<RN / 4>(p % W)] = rb[i];
    }
}

// 짝수 번째 비트만 모으기: ...f e d c b a → ...e c a
__device__ __forceinline__ int even_bits(int v) {
    int r = 0;
    #pragma unroll
    for (int i = 0; i < 12; i++) r |= ((v >> (2 * i)) & 1) << i;
    return r;
}

// id번째로 시작하는 블록이 C의 어느 타일을 맡을지 정함. G = 한 줄의 타일 수 (8 이상의 2의 거듭제곱)
//   ORDER = 0: 가로로 한 줄씩
//   ORDER = 1: 8×8 묶음씩
//   ORDER = 2: 모턴 (Z를 반복)
template <int ORDER>
__device__ __forceinline__ void place(int id, int G, int& bx, int& by) {
    if (ORDER == 0) { bx = id % G; by = id / G; }
    if (ORDER == 1) {
        int group = id / 64, in = id % 64, g = G / 8;
        bx = group % g * 8 + in % 8;
        by = group / g * 8 + in / 8;
    }
    if (ORDER == 2) { bx = even_bits(id); by = even_bits(id >> 1); }
}

// 스레드 하나가 C의 RM행 × RN열 조각을 맡음
// 다음 타일을 미리 부탁해 두고, 오는 동안 계산함 (prefetch)
template <int RM, int RN, int ORDER>
__global__ void regtile(const float* A, const float* B, float* C, int n) {
    __shared__ float4 As[TK][P * RM / 4];
    __shared__ float4 Bs[TK][P * RN / 4];

    int tx = threadIdx.x, ty = threadIdx.y, t = ty * P + tx;
    int bx, by;
    place<ORDER>(blockIdx.x, n / (P * RN), bx, by);
    int y0 = by * P * RM, x0 = bx * P * RN;

    float s[RM][RN];                             // 결과: 전부 레지스터에 있음
    #pragma unroll
    for (int i = 0; i < RM; i++)
        #pragma unroll
        for (int j = 0; j < RN; j++) s[i][j] = 0;

    float4 ra[4], rb[RN / 2];                    // 읽어 온 다음 타일
    load<RM, RN>(A, B, n, 0, t, y0, x0, ra, rb);

    for (int K = 0; K < n; K += TK) {
        store<RM, RN>(As, Bs, t, ra, rb);
        __syncthreads();

        if (K + TK < n) load<RM, RN>(A, B, n, K + TK, t, y0, x0, ra, rb);

        // RM + RN개 꺼내서 RM × RN번 계산
        for (int k = 0; k < TK; k++) {
            float a[RM], b[RN];
            #pragma unroll
            for (int u = 0; u < RM / 4; u++) {
                float4 v = As[k][slot<RM / 4>(ty * (RM / 4) + u)];
                a[u*4] = v.x; a[u*4+1] = v.y; a[u*4+2] = v.z; a[u*4+3] = v.w;
            }
            #pragma unroll
            for (int u = 0; u < RN / 4; u++) {
                float4 v = Bs[k][slot<RN / 4>(tx * (RN / 4) + u)];
                b[u*4] = v.x; b[u*4+1] = v.y; b[u*4+2] = v.z; b[u*4+3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < RM; i++)
                #pragma unroll
                for (int j = 0; j < RN; j++) s[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    // 결과 쓰기
    float* pc = C + (y0 + ty * RM) * n + x0 + tx * RN;
    #pragma unroll
    for (int i = 0; i < RM; i++)
        #pragma unroll
        for (int u = 0; u < RN / 4; u++)
            *(float4*)(pc + i * n + u * 4) =
                make_float4(s[i][u*4], s[i][u*4+1], s[i][u*4+2], s[i][u*4+3]);
}

template <int RM, int RN, int ORDER>
void launch(const float* A, const float* B, float* C, int n) {
    int blocks = (n / (P * RN)) * (n / (P * RM));  // 한 줄로 띄우고 자리는 place가 정함
    regtile<RM, RN, ORDER><<<blocks, dim3(P, P)>>>(A, B, C, n);
}

void run(int mode, const float* A, const float* B, float* C, int n) {
    if (mode == 0) {
        float one = 1, zero = 0;
        // cuBLAS는 세로 방향 저장이 기준이라 A와 B를 바꿔 넣음
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                    &one, B, n, A, n, &zero, C, n);
    }
    if (mode == 1) launch<8, 8, 0>(A, B, C, n);
    if (mode == 2) launch<8, 8, 1>(A, B, C, n);
    if (mode == 3) launch<8, 8, 2>(A, B, C, n);
}

void test(int n, int repeat) {
    const char* name[4] = {"cublas", "8x8 row", "8x8 square", "8x8 morton"};
    size_t cnt = (size_t)n * n, bytes = sizeof(float) * cnt;
    float* h   = (float*)malloc(bytes);
    float* ref = (float*)malloc(bytes);
    float* r   = (float*)malloc(bytes);
    for (size_t i = 0; i < cnt; i++) h[i] = rand() / (float)RAND_MAX;

    float *A, *B, *C;
    cudaMalloc(&A, bytes); cudaMalloc(&B, bytes); cudaMalloc(&C, bytes);
    cudaMemcpy(A, h, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(B, h, bytes, cudaMemcpyHostToDevice);

    printf("N = %d\n", n);
    for (int mode = 0; mode < 4; mode++) {
        cudaMemset(C, 0, bytes);
        run(mode, A, B, C, n);                   // 한 번 미리 돌리기
        cudaDeviceSynchronize();
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeat; i++) run(mode, A, B, C, n);
        cudaDeviceSynchronize();
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count() / repeat;

        float* out = mode == 0 ? ref : r;        // cuBLAS 결과를 기준으로 비교
        cudaMemcpy(out, C, bytes, cudaMemcpyDeviceToHost);
        double err = 0;
        size_t bad = 0;                          // 0 이하이거나 NaN인 칸 (있으면 안 됨)
        for (size_t i = 0; i < cnt; i++) {
            if (!(out[i] > 0) || !(ref[i] > 0)) { bad++; continue; }
            err = fmax(err, fabs(out[i] - ref[i]) / ref[i]);
        }
        printf("  %-15s %8.2f ms, %6.0f GFLOPS, diff %.1e, bad %zu\n",
               name[mode], ms, 2.0 * n * n * n / ms / 1e6, err, bad);
    }
    cudaFree(A); cudaFree(B); cudaFree(C);
    free(h); free(ref); free(r);
}

int main() {
    cublasCreate(&cb);
    test(2048, 100);
    test(8192, 5);
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    cublasDestroy(cb);
    return 0;
}
