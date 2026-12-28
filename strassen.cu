#include <stdio.h>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// 슈트라센-위노그라드 행렬곱: 곱셈 8번 → 7번, 덧셈은 커널 3개로 합침
// 행렬은 가로 방향으로 저장. ld = 한 행에서 다음 행까지의 간격

cublasHandle_t cb;
bool skip_mul = false;   // true면 곱셈을 건너뛰고 덧셈 시간만 잼
bool merge    = false;   // true면 두 단의 덧셈을 한 번에 합침
bool small_W  = false;   // true면 합 S와 T를 7개씩만 만들고 자리를 다시 씀 (VRAM을 아낌)
bool pad      = false;   // true면 A쪽 합(S)의 줄 간격을 2의 거듭제곱으로 늘림

// S의 줄 간격. cuBLAS는 A의 간격이 2의 거듭제곱일 때 가장 빠름 (B와 C는 상관없음)
size_t s_pitch(size_t h) {
    if (!pad) return h;
    size_t p = 1;
    while (p < h) p *= 2;
    return p;
}

// 스레드 하나가 h×h 조각에서 맡는 가로 4칸의 위치
#define MY_SPOT(h)                                              \
    size_t id = (size_t)blockIdx.x * 256 + threadIdx.x;         \
    if (id >= (size_t)(h) * (h) / 4) return;                    \
    size_t row = id / ((h) / 4), col = id % ((h) / 4) * 4;

__device__ __forceinline__ float4 get(const float* p, size_t i) { return *(const float4*)(p + i); }
__device__ __forceinline__ void put(float* p, size_t i, float4 v) { *(float4*)(p + i) = v; }
__device__ __forceinline__ float4 add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 sub(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

// A 네 조각을 한 번만 읽어서 S1~S4를 한꺼번에 만들기 (S는 h행짜리 4개가 이어져 있고, 줄 간격은 ls)
__global__ void make_S(const float* A, size_t ld, float* S, size_t ls, int h) {
    MY_SPOT(h);
    size_t i = row * ld + col, o = row * ls + col, q = h * ls;
    float4 a11 = get(A, i),          a12 = get(A, i + h);
    float4 a21 = get(A, i + h * ld), a22 = get(A, i + h * ld + h);
    float4 s1 = add(a21, a22), s2 = sub(s1, a11);
    put(S, o, s1);
    put(S, o + q, s2);
    put(S, o + 2 * q, sub(a11, a21));
    put(S, o + 3 * q, sub(a12, s2));
}

// B 네 조각으로 T1~T4 만들기
__global__ void make_T(const float* B, size_t ld, float* T, int h) {
    MY_SPOT(h);
    size_t i = row * ld + col, o = row * h + col, q = (size_t)h * h;
    float4 b11 = get(B, i),          b12 = get(B, i + h);
    float4 b21 = get(B, i + h * ld), b22 = get(B, i + h * ld + h);
    float4 t1 = sub(b12, b11), t2 = sub(b22, t1);
    put(T, o, t1);
    put(T, o + q, t2);
    put(T, o + 2 * q, sub(b22, b12));
    put(T, o + 3 * q, sub(t2, b21));
}

// 곱 7개를 합쳐서 C 완성하기
// 들어올 때: C11 = P2, C12 = P3, C21 = P4, C22 = P7, M = P1, P5, P6
__global__ void make_C(float* C, size_t ld, const float* M, int h) {
    MY_SPOT(h);
    size_t i = row * ld + col, o = row * h + col, q = (size_t)h * h;
    size_t i12 = i + h, i21 = i + h * ld, i22 = i21 + h;
    float4 p1 = get(M, o), p5 = get(M, o + q), p6 = get(M, o + 2 * q);
    float4 p2 = get(C, i), p3 = get(C, i12), p4 = get(C, i21), p7 = get(C, i22);
    float4 u2 = add(p1, p6), u3 = add(u2, p7);
    put(C, i, add(p1, p2));
    put(C, i12, add(add(u2, p5), p3));
    put(C, i21, sub(u3, p4));
    put(C, i22, add(u3, p5));
}

// ---------------- 두 단을 한 번에 합친 덧셈 ----------------
// 행렬을 4×4 = 16조각으로 나누고, 곱 49개를 (바깥 p, 안쪽 q)로 셈 (둘 다 0~6)
// 조각 번호: 0 = 왼쪽 위, 1 = 오른쪽 위, 2 = 왼쪽 아래, 3 = 오른쪽 아래

// 더하지 않고 원래 조각을 그대로 쓰는 곱의 번호를 비트로 표시
#define PLAIN_A 0x0B   // P1 = A11, P2 = A12, P4 = A22
#define PLAIN_B 0x07   // P1 = B11, P2 = B21, P3 = B22
#define IN_C    0x4E   // P2, P3, P4, P7은 C 자리에 바로 씀

__host__ __device__ __forceinline__ int bits(int m) {
    int c = 0;
    #pragma unroll
    for (int i = 0; i < 7; i++) c += (m >> i) & 1;
    return c;
}
// p와 q가 모두 mask에 있으면 따로 둘 자리가 필요 없음
__host__ __device__ __forceinline__ bool plain(int mask, int p, int q) {
    return ((mask >> p) & 1) && ((mask >> q) & 1);
}
// (p, q)번 조각이 중간 결과의 몇 번째 자리에 있는지
__host__ __device__ __forceinline__ int slot(int mask, int p, int q) {
    int skipped = bits(mask & ((1 << p) - 1)) * bits(mask);
    if ((mask >> p) & 1) skipped += bits(mask & ((1 << q) - 1));
    return p * 7 + q - skipped;
}
// 바깥 조각 u 안의 안쪽 조각 v가 시작하는 위치
__host__ __device__ __forceinline__ size_t piece(int u, int v, size_t ld, int h) {
    return (size_t)(u / 2 * 2 + v / 2) * h * ld + (size_t)(u % 2 * 2 + v % 2) * h;
}

// 네 조각에서 곱 7개의 왼쪽(A), 오른쪽(B) 재료 만들기
__device__ __forceinline__ void seven_A(const float4* a, float4* s) {
    float4 s1 = add(a[2], a[3]), s2 = sub(s1, a[0]);
    s[0] = a[0];  s[1] = a[1];  s[2] = sub(a[1], s2);  s[3] = a[3];
    s[4] = s1;    s[5] = s2;    s[6] = sub(a[0], a[2]);
}
__device__ __forceinline__ void seven_B(const float4* b, float4* t) {
    float4 t1 = sub(b[1], b[0]), t2 = sub(b[3], t1);
    t[0] = b[0];  t[1] = b[2];  t[2] = b[3];  t[3] = sub(t2, b[2]);
    t[4] = t1;    t[5] = t2;    t[6] = sub(b[3], b[1]);
}

// 16조각을 한 번만 읽어서 필요한 합 40개를 모두 만들기
template <bool IS_A>
__global__ void make_40(const float* X, size_t ld, float* W, size_t lw, int h) {
    MY_SPOT(h);
    const int mask = IS_A ? PLAIN_A : PLAIN_B;
    size_t i = row * ld + col, o = row * lw + col, sq = h * lw;

    float4 outer[4][7];                          // [안쪽 조각][바깥 곱]
    #pragma unroll
    for (int v = 0; v < 4; v++) {
        float4 x[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) x[u] = get(X, i + piece(u, v, ld, h));
        if (IS_A) seven_A(x, outer[v]); else seven_B(x, outer[v]);
    }
    #pragma unroll
    for (int p = 0; p < 7; p++) {
        float4 x[4], y[7];
        #pragma unroll
        for (int v = 0; v < 4; v++) x[v] = outer[v][p];
        if (IS_A) seven_A(x, y); else seven_B(x, y);
        #pragma unroll
        for (int q = 0; q < 7; q++)
            if (!plain(mask, p, q)) put(W, o + slot(mask, p, q) * sq, y[q]);
    }
}

// 바깥 곱 p의 재료에 바깥 조각 u가 몇 배로 들어가는지 (seven_A, seven_B와 같은 식)
__host__ __device__ constexpr int coef(bool is_A, int p, int u) {
    return is_A ? (p == 0 ? (u == 0) : p == 1 ? (u == 1) : p == 2 ? (u < 2 ? 1 : -1)
                 : p == 3 ? (u == 3) : p == 4 ? (u >= 2) : p == 5 ? (u >= 2) - (u == 0)
                 :          (u == 0) - (u == 2))
                : (p == 0 ? (u == 0) : p == 1 ? (u == 2) : p == 2 ? (u == 3)
                 : p == 3 ? (u == 0 || u == 3 ? 1 : -1) : p == 4 ? (u == 1) - (u == 0)
                 : p == 5 ? (u == 3) - (u == 1) + (u == 0) : (u == 3) - (u == 1));
}

// 바깥 곱 OUT 하나에 필요한 합 7개만 만들기. 원래 조각을 그대로 쓰는 것은 건너뜀
template <bool IS_A, int OUT>
__global__ void make_7(const float* X, size_t ld, float* W, size_t lw, int h) {
    MY_SPOT(h);
    const int mask = IS_A ? PLAIN_A : PLAIN_B;
    size_t i = row * ld + col, o = row * lw + col, sq = h * lw;
    float4 x[4], y[7];
    #pragma unroll
    for (int v = 0; v < 4; v++) {
        x[v] = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int c = coef(IS_A, OUT, u);
            if (c > 0) x[v] = add(x[v], get(X, i + piece(u, v, ld, h)));
            if (c < 0) x[v] = sub(x[v], get(X, i + piece(u, v, ld, h)));
        }
    }
    if (IS_A) seven_A(x, y); else seven_B(x, y);
    #pragma unroll
    for (int q = 0; q < 7; q++)
        if (!plain(mask, OUT, q)) put(W, o + q * sq, y[q]);
}

template <bool IS_A>
void launch_7(int p, int blocks, const float* X, size_t ld, float* W, size_t lw, int h) {
    if (p == 0) make_7<IS_A, 0><<<blocks, 256>>>(X, ld, W, lw, h);
    if (p == 1) make_7<IS_A, 1><<<blocks, 256>>>(X, ld, W, lw, h);
    if (p == 2) make_7<IS_A, 2><<<blocks, 256>>>(X, ld, W, lw, h);
    if (p == 3) make_7<IS_A, 3><<<blocks, 256>>>(X, ld, W, lw, h);
    if (p == 4) make_7<IS_A, 4><<<blocks, 256>>>(X, ld, W, lw, h);
    if (p == 5) make_7<IS_A, 5><<<blocks, 256>>>(X, ld, W, lw, h);
    if (p == 6) make_7<IS_A, 6><<<blocks, 256>>>(X, ld, W, lw, h);
}

__device__ __forceinline__ int c_place(int p) { return p == 6 ? 3 : p - 1; }

// 바깥 곱 p에 속한 안쪽 곱 7개를 읽어서 네 조각으로 합치기
__device__ __forceinline__ void inner_C(const float* C, size_t i, size_t ld, const float* M,
                                        size_t o, int h, int p, float4* r) {
    float4 m[7];
    #pragma unroll
    for (int q = 0; q < 7; q++)
        m[q] = plain(IN_C, p, q) ? get(C, i + piece(c_place(p), c_place(q), ld, h))
                                 : get(M, o + slot(IN_C, p, q) * (size_t)h * h);
    float4 u2 = add(m[0], m[5]), u3 = add(u2, m[6]);
    r[0] = add(m[0], m[1]);
    r[1] = add(add(u2, m[4]), m[2]);
    r[2] = sub(u3, m[3]);
    r[3] = add(u3, m[4]);
}

__device__ __forceinline__ void add4(float4* d, const float4* a, const float4* b) {
    #pragma unroll
    for (int v = 0; v < 4; v++) d[v] = add(a[v], b[v]);
}
__device__ __forceinline__ void sub4(float4* d, const float4* a, const float4* b) {
    #pragma unroll
    for (int v = 0; v < 4; v++) d[v] = sub(a[v], b[v]);
}

// 곱 49개를 한 번씩만 읽어서 C의 16조각 완성하기
__global__ void make_C16(float* C, size_t ld, const float* M, int h) {
    MY_SPOT(h);
    size_t i = row * ld + col, o = row * h + col;
    float4 r1[4], r[4], c[4][4];
    inner_C(C, i, ld, M, o, h, 0, r1);
    inner_C(C, i, ld, M, o, h, 1, r);  add4(c[0], r1, r);     // C11 = P1 + P2
    inner_C(C, i, ld, M, o, h, 5, r);  add4(c[1], r1, r);     // U2  = P1 + P6
    inner_C(C, i, ld, M, o, h, 6, r);  add4(c[2], c[1], r);   // U3  = U2 + P7
    inner_C(C, i, ld, M, o, h, 4, r);  add4(c[1], c[1], r);   // U2 + P5
                                       add4(c[3], c[2], r);   // C22 = U3 + P5
    inner_C(C, i, ld, M, o, h, 2, r);  add4(c[1], c[1], r);   // C12 = U2 + P5 + P3
    inner_C(C, i, ld, M, o, h, 3, r);  sub4(c[2], c[2], r);   // C21 = U3 - P4
    #pragma unroll
    for (int u = 0; u < 4; u++)
        #pragma unroll
        for (int v = 0; v < 4; v++) put(C, i + piece(u, v, ld, h), c[u][v]);
}

// 중간 결과를 둘 자리의 크기 (float 개수)
size_t work_size(size_t n, int level) {
    if (level == 0) return 0;
    if (merge && level % 2 == 0) {
        size_t h = n / 4;
        size_t k = small_W ? 7 : 40;             // 한꺼번에 들고 있는 합의 수 (S와 T 각각)
        return k * h * s_pitch(h) + (k + 33) * h * h + work_size(h, level - 2);
    }
    size_t h = n / 2;
    return 4 * h * s_pitch(h) + 7 * h * h + work_size(h, level - 1);
}

// level번 반으로 나누는 행렬곱. W는 중간 결과를 둘 자리
void mul(const float* A, size_t la, const float* B, size_t lb,
         float* C, size_t lc, int n, int level, float* W) {
    if (level == 0) {
        float one = 1, zero = 0;
        // cuBLAS는 세로 방향 저장이 기준이라 A와 B를 바꿔 넣음
        if (!skip_mul)
            cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                        &one, B, (int)lb, A, (int)la, &zero, C, (int)lc);
        return;
    }

    if (merge && level % 2 == 0) {               // 두 단을 한꺼번에
        int h = n / 4;
        size_t sq = (size_t)h * h;
        int blocks = (int)((sq / 4 + 255) / 256);
        size_t ls = s_pitch(h);                  // S의 줄 간격
        size_t k = small_W ? 7 : 40;
        float *S = W, *T = W + k * h * ls, *M = T + k * sq, *next = M + 33 * sq;

        if (!small_W) {
            make_40<true><<<blocks, 256>>>(A, la, S, ls, h);
            make_40<false><<<blocks, 256>>>(B, lb, T, h, h);
        }

        const int qa[7] = {0, 1, 0, 3, 0, 0, 0}; // 그대로 쓰는 곱이 어느 조각인지
        const int qb[7] = {0, 2, 3, 0, 0, 0, 0};
        const int qc[7] = {0, 0, 1, 2, 0, 0, 3};
        for (int p = 0; p < 7; p++) {
            if (small_W) {                       // 앞의 합 7개는 다 썼으니 덮어씀
                launch_7<true>(p, blocks, A, la, S, ls, h);
                launch_7<false>(p, blocks, B, lb, T, h, h);
            }
            for (int q = 0; q < 7; q++) {
                bool pa = plain(PLAIN_A, p, q), pb = plain(PLAIN_B, p, q), pc = plain(IN_C, p, q);
                const float* X = pa ? A + piece(qa[p], qa[q], la, h) : S + (small_W ? q : slot(PLAIN_A, p, q)) * (h * ls);
                const float* Y = pb ? B + piece(qb[p], qb[q], lb, h) : T + (small_W ? q : slot(PLAIN_B, p, q)) * sq;
                float*       Z = pc ? C + piece(qc[p], qc[q], lc, h) : M + slot(IN_C, p, q) * sq;
                mul(X, pa ? la : ls, Y, pb ? lb : h, Z, pc ? lc : h, h, level - 2, next);
            }
        }

        make_C16<<<blocks, 256>>>(C, lc, M, h);
        return;
    }

    int h = n / 2, l = level - 1;
    size_t q = (size_t)h * h;
    int blocks = (int)((q / 4 + 255) / 256);
    size_t ls = s_pitch(h), qs = h * ls;         // S의 줄 간격과 조각 하나의 크기
    float *S = W, *T = W + 4 * qs, *M = T + 4 * q, *next = M + 3 * q;

    make_S<<<blocks, 256>>>(A, la, S, ls, h);
    make_T<<<blocks, 256>>>(B, lb, T, h);

    const float *A12 = A + h, *A22 = A + h * la + h;
    const float *B21 = B + h * lb, *B22 = B21 + h;
    float *C12 = C + h, *C21 = C + h * lc, *C22 = C21 + h;

    mul(A,         la, B,         lb, M,         h,  h, l, next);  // P1 = A11 × B11
    mul(A12,       la, B21,       lb, C,         lc, h, l, next);  // P2 = A12 × B21
    mul(S + 3 * qs, ls, B22,       lb, C12,       lc, h, l, next);  // P3 = S4  × B22
    mul(A22,       la, T + 3 * q, h,  C21,       lc, h, l, next);  // P4 = A22 × T4
    mul(S,         ls, T,         h,  M + q,     h,  h, l, next);  // P5 = S1  × T1
    mul(S + qs,    ls, T + q,     h,  M + 2 * q, h,  h, l, next);  // P6 = S2  × T2
    mul(S + 2 * qs, ls, T + 2 * q, h,  C22,       lc, h, l, next);  // P7 = S3  × T3

    make_C<<<blocks, 256>>>(C, lc, M, h);
}

// 0~1 사이의 난수로 채우기
__global__ void fill(float* p, size_t cnt, unsigned seed) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    unsigned x = (unsigned)i * 2654435761u + seed;
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;
    p[i] = (x >> 8) / 16777216.0f;
}

// cuBLAS 결과와 비교. out[0] = 가장 큰 상대 오차(비트 그대로), out[1] = 0 이하나 NaN인 칸 수
__global__ void compare(const float* c, const float* ref, size_t cnt, int* out) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    if (!(c[i] > 0) || !(ref[i] > 0)) { atomicAdd(&out[1], 1); return; }
    float d = fabsf(c[i] - ref[i]) / ref[i];
    int bits = __float_as_int(d);
    if (bits > out[0]) atomicMax(&out[0], bits);
}

double timed(const float* A, size_t la, const float* B, float* C, int n, int level, float* W, int repeat) {
    mul(A, la, B, n, C, n, n, level, W);          // 한 번 미리 돌리기
    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) mul(A, la, B, n, C, n, n, level, W);
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start).count() / repeat;
}

void test(int n, int repeat) {
    struct Case { const char* name; int level; bool merge, pad, small_W; };
    const Case cases[] = {
        {"1-level pad",        1, false, true, false},
        {"2-level merged pad", 2, true,  true, false},
        {"2-level small pad",  2, true,  true, true},   // S와 T를 7개씩만 만들기
        {"3-level merged pad", 3, true,  true, false},
        {"3-level small pad",  3, true,  true, true},
    };
    size_t cnt = (size_t)n * n, avail, total;
    cudaMemGetInfo(&avail, &total);
    double room = avail * 0.95 - 4.0 * cnt * 4;  // 행렬 네 개를 뺀 나머지 바이트

    size_t big = 1;                              // 간격을 늘린 A 전체를 둘 자리
    while (big < (size_t)n) big *= 2;
    size_t work = n * big;
    for (const Case& c : cases) {
        merge = c.merge; pad = c.pad; small_W = c.small_W;
        size_t w = work_size(n, c.level);
        if (w * 4.0 <= room && w > work) work = w;
    }
    merge = pad = small_W = false;
    printf("N = %d  (%.1f GB of %.1f GB free)\n", n, (4 * cnt + work) * 4 / 1e9, avail / 1e9);
    if (work * 4.0 > room) { printf("  not enough VRAM, skipped\n"); return; }

    float *A = 0, *B = 0, *C = 0, *ref = 0, *W = 0;
    int* out = 0;
    bool ok = cudaMalloc(&A, cnt * 4) == cudaSuccess && cudaMalloc(&B, cnt * 4) == cudaSuccess
           && cudaMalloc(&C, cnt * 4) == cudaSuccess && cudaMalloc(&ref, cnt * 4) == cudaSuccess
           && cudaMalloc(&W, work * 4) == cudaSuccess && cudaMalloc(&out, 8) == cudaSuccess;
    if (ok) {
        int blocks = (int)((cnt + 255) / 256);
        fill<<<blocks, 256>>>(A, cnt, 1u);
        fill<<<blocks, 256>>>(B, cnt, 777u);

        double base = timed(A, n, B, ref, n, 0, W, repeat);
        printf("  %-18s %8.2f ms, %6.0f GFLOPS\n", "cublas", base, 2.0 * n * n * n / base / 1e6);
        if (big > (size_t)n) {                   // 보통 cuBLAS도 A의 간격을 늘려서 재기 (복사 시간은 뺌)
            cudaMemcpy2D(W, big * 4, A, (size_t)n * 4, (size_t)n * 4, n, cudaMemcpyDeviceToDevice);
            double ms = timed(W, big, B, C, n, 0, 0, repeat);
            printf("  %-18s %8.2f ms, %6.0f GFLOPS, %+5.1f%%\n", "cublas pad",
                   ms, 2.0 * n * n * n / ms / 1e6, (base / ms - 1) * 100);
        }

        for (const Case& c : cases) {
            merge = c.merge; pad = c.pad; small_W = c.small_W;
            size_t w = work_size(n, c.level);
            if (w > work) { printf("  %-18s skipped (needs %.1f GB more)\n", c.name, (w - work) * 4 / 1e9); continue; }
            cudaMemset(C, 0, cnt * 4);
            double ms = timed(A, n, B, C, n, c.level, W, repeat);

            int r[2] = {0, 0};
            cudaMemcpy(out, r, 8, cudaMemcpyHostToDevice);
            compare<<<blocks, 256>>>(C, ref, cnt, out);
            cudaMemcpy(r, out, 8, cudaMemcpyDeviceToHost);
            float diff = *(float*)&r[0];

            skip_mul = true;                     // 덧셈만 따로 재기
            double adds = timed(A, n, B, C, n, c.level, W, repeat);
            skip_mul = false;

            printf("  %-18s %8.2f ms, %6.0f GFLOPS, %+5.1f%%, add %6.2f ms, extra %4.1f GB, diff %.1e, bad %d\n",
                   c.name, ms, 2.0 * n * n * n / ms / 1e6, (base / ms - 1) * 100, adds, w * 4 / 1e9, diff, r[1]);
        }
        merge = pad = small_W = false;
    } else {
        printf("  could not allocate VRAM, skipped\n");
        cudaGetLastError();
    }
    cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(ref); cudaFree(W); cudaFree(out);
}

int main() {
    cublasCreate(&cb);
    test(10240, 8);
    test(12288, 6);
    test(14336, 4);
    test(16384, 4);
    test(20480, 3);
    printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    cublasDestroy(cb);
    return 0;
}
