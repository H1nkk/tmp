#include <chrono>
#include <iostream>
#include <memory.h>
#include <riscv_vector.h>

using namespace std;

void fill_zeros(float* mem, size_t cnt) {
	size_t vl = __riscv_vsetvl_e32m1(cnt);
	vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	__riscv_vse32_v_f32m1(mem, zero, vl);
}
// не используется
void gemm_v01(int M, int N, int K, const float* A, const float* B, float* C) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            C[i * N + j] = 0;
            for (int k = 0; k < K; ++k) {
                C[i * N + j] += A[i * K + k] * B[j + k * N];
            }
        }
    }
}

// не используется
void gemm_v11(int M, int N, int K, const float * A, const float * B, float * C) {
    for (int i = 0; i < M; ++i)
    {
        float * c = C + i * N;
        for (int j = 0; j < N; ++j)
            c[j] = 0;
        for (int k = 0; k < K; ++k)
        {
            const float * b = B + k * N;
            float a = A[i*K + k];
            for (int j = 0; j < N; ++j)
                c[j] += a * b[j];
        }
    }
}

// не используется
 void gemm_v21(int M, int N, int K, const float * A, const float * B, float * C) {
    for (int i = 0; i < M; ++i)
    {
        float * c = C + i * N;
        for (int j = 0; j < N; j += 8) {
			fill_zeros(c + j + 0, 8);

		}
        //    _mm256_storeu_ps(c + j + 0, _mm256_setzero_ps());

        for (int k = 0; k < K; ++k)
        {
            const float * b = B + k * N;
            float a = A[i*K + k];
            for (int j = 0; j < N; j += 16)
            {
				size_t vl = __riscv_vsetvl_e32m1(8);
				vfloat32m1_t b_loaded = __riscv_vle32_v_f32m1(b + j + 0, vl);
				vfloat32m1_t c_loaded = __riscv_vle32_v_f32m1(c + j + 0, vl);
				vfloat32m1_t fmadd_res = __riscv_vfmadd_vf_f32m1(b_loaded, a, c_loaded, vl);
				__riscv_vse32_v_f32m1(c + j + 0, fmadd_res, vl);
				
				vl = __riscv_vsetvl_e32m1(8);
				b_loaded = __riscv_vle32_v_f32m1(b + j + 8, vl);
				c_loaded = __riscv_vle32_v_f32m1(c + j + 8, vl);
				fmadd_res = __riscv_vfmadd_vf_f32m1(b_loaded, a, c_loaded, vl);
				__riscv_vse32_v_f32m1(c + j + 8, fmadd_res, vl);
				
            }
        }
		
    }
} 

// не используется




struct buf_t {
    float * p;
    int n;

    buf_t(int size) : n(size), p(new float[size * 4]) {}
    ~buf_t() { delete[] p; }
};



void micro_6x16(int K, const float * A, int lda, int step, 
    const float * B, int ldb, float * C, int ldc) {
	size_t vl = __riscv_vsetvl_e32m1(8);
	
	vfloat32m1_t c00 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c10 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c20 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c30 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c40 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c50 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c01 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c11 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c21 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c31 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c41 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	vfloat32m1_t c51 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
	
    const int offset0 = lda * 0;
    const int offset1 = lda * 1;
    const int offset2 = lda * 2;
    const int offset3 = lda * 3;
    const int offset4 = lda * 4;
    const int offset5 = lda * 5;
	
	vfloat32m1_t b0, b1;
	float a0, a1;
    // __m256 b0, b1, a0, a1;
//#pragma omp parallel for
    for (int k = 0; k < K; k++)
    {
		b0 = __riscv_vle32_v_f32m1(B + 0, vl);
        // b0 = _mm256_loadu_ps(B + 0);
		b1 = __riscv_vle32_v_f32m1(B + 8, vl);
        // b1 = _mm256_loadu_ps(B + 8);
		a0 = A[offset0];
		a1 = A[offset1];
        // a0 = _mm256_set1_ps(A[offset0]);
        // a1 = _mm256_set1_ps(A[offset1]);
		
        c00 = __riscv_vfmadd_vf_f32m1(b0, a0, c00, vl);
        c01 = __riscv_vfmadd_vf_f32m1(b1, a0, c01, vl);
		// c00 = _mm256_fmadd_ps(a0, b0, c00);
        // c01 = _mm256_fmadd_ps(a0, b1, c01);
		
		c10 = __riscv_vfmadd_vf_f32m1(b0, a1, c10, vl);
        c11 = __riscv_vfmadd_vf_f32m1(b1, a1, c11, vl);
        // c10 = _mm256_fmadd_ps(a1, b0, c10);
        // c11 = _mm256_fmadd_ps(a1, b1, c11);
		
        a0 = A[offset2];
        a1 = A[offset3];
		
		c20 = __riscv_vfmadd_vf_f32m1(b0, a0, c20, vl);
        c21 = __riscv_vfmadd_vf_f32m1(b1, a0, c21, vl);
        // c20 = _mm256_fmadd_ps(a0, b0, c20);
        // c21 = _mm256_fmadd_ps(a0, b1, c21);
		
		c30 = __riscv_vfmadd_vf_f32m1(b0, a1, c30, vl);
        c31 = __riscv_vfmadd_vf_f32m1(b1, a1, c31, vl);
        // c30 = _mm256_fmadd_ps(a1, b0, c30);
        // c31 = _mm256_fmadd_ps(a1, b1, c31);
		
        a0 = A[offset4];
        a1 = A[offset5];
		
		c40 = __riscv_vfmadd_vf_f32m1(b0, a0, c40, vl);
        c41 = __riscv_vfmadd_vf_f32m1(b1, a0, c41, vl);
        // c40 = _mm256_fmadd_ps(a0, b0, c40);
        // c41 = _mm256_fmadd_ps(a0, b1, c41);
		
		c50 = __riscv_vfmadd_vf_f32m1(b0, a1, c50, vl);
        c51 = __riscv_vfmadd_vf_f32m1(b1, a1, c51, vl);
        // c50 = _mm256_fmadd_ps(a1, b0, c50);
        // c51 = _mm256_fmadd_ps(a1, b1, c51);
		
        B += ldb; A += step;
    }
    
	vfloat32m1_t C_loaded = __riscv_vle32_v_f32m1(C + 0, vl);
	vfloat32m1_t tmp_sum = __riscv_vfadd_vv_f32m1(c00, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 0, tmp_sum, vl);
	//_mm256_storeu_ps(C + 0, _mm256_add_ps(c00, _mm256_loadu_ps(C + 0)));
	
	C_loaded = __riscv_vle32_v_f32m1(C + 8, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c01, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 8, tmp_sum, vl);
    // _mm256_storeu_ps(C + 8, _mm256_add_ps(c01, _mm256_loadu_ps(C + 8)));
    C += ldc;
	
	
	C_loaded = __riscv_vle32_v_f32m1(C + 0, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c10, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 0, tmp_sum, vl);
    // _mm256_storeu_ps(C + 0, _mm256_add_ps(c10, _mm256_loadu_ps(C + 0)));
	
	C_loaded = __riscv_vle32_v_f32m1(C + 8, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c11, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 8, tmp_sum, vl);
    //_mm256_storeu_ps(C + 8, _mm256_add_ps(c11, _mm256_loadu_ps(C + 8)));
    C += ldc;
	
	
	C_loaded = __riscv_vle32_v_f32m1(C + 0, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c20, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 0, tmp_sum, vl);
    // _mm256_storeu_ps(C + 0, _mm256_add_ps(c20, _mm256_loadu_ps(C + 0)));
	
	C_loaded = __riscv_vle32_v_f32m1(C + 8, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c21, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 8, tmp_sum, vl);
    // _mm256_storeu_ps(C + 8, _mm256_add_ps(c21, _mm256_loadu_ps(C + 8)));
    C += ldc;
	
	
	C_loaded = __riscv_vle32_v_f32m1(C + 0, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c30, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 0, tmp_sum, vl);
    // _mm256_storeu_ps(C + 0, _mm256_add_ps(c30, _mm256_loadu_ps(C + 0)));
	
	C_loaded = __riscv_vle32_v_f32m1(C + 8, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c31, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 8, tmp_sum, vl);
	//_mm256_storeu_ps(C + 8, _mm256_add_ps(c31, _mm256_loadu_ps(C + 8)));
    C += ldc;
	
	
	C_loaded = __riscv_vle32_v_f32m1(C + 0, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c40, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 0, tmp_sum, vl);
    // _mm256_storeu_ps(C + 0, _mm256_add_ps(c40, _mm256_loadu_ps(C + 0)));
	
	C_loaded = __riscv_vle32_v_f32m1(C + 8, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c41, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 8, tmp_sum, vl);
    // _mm256_storeu_ps(C + 8, _mm256_add_ps(c41, _mm256_loadu_ps(C + 8)));
    C += ldc;
	
	C_loaded = __riscv_vle32_v_f32m1(C + 0, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c50, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 0, tmp_sum, vl);
    //_mm256_storeu_ps(C + 0, _mm256_add_ps(c50, _mm256_loadu_ps(C + 0)));
	
	C_loaded = __riscv_vle32_v_f32m1(C + 8, vl);
	tmp_sum = __riscv_vfadd_vv_f32m1(c51, C_loaded, vl);
	__riscv_vse32_v_f32m1(C + 8, tmp_sum, vl);
    //_mm256_storeu_ps(C + 8, _mm256_add_ps(c51, _mm256_loadu_ps(C + 8)));
}

void init_c(int M, int N, float * C, int ldc) {
    // #pragma omp parallel for // супернеправильный результат, до последних строк не дошел вообще
	for (int i = 0; i < M; ++i) {
		//#pragma omp parallel for
        for (int j = 0; j < N; j += 8)
			fill_zeros(C + j, 8);
		C += ldc;
	}
}

void reorder_b_16(int K, const float * B, int ldb, float * bufB) {
	size_t vl = __riscv_vsetvl_e32m1(8);
	// #pragma omp parallel for // неправильный результат
	for (int k = 0; k < K; ++k)
    {
        __riscv_vse32_v_f32m1(bufB + 0, __riscv_vle32_v_f32m1(B + 0, vl), vl);
		// _mm256_storeu_ps(bufB + 0, _mm256_loadu_ps(B + 0));
		
		__riscv_vse32_v_f32m1(bufB + 8, __riscv_vle32_v_f32m1(B + 8, vl), vl);
        //_mm256_storeu_ps(bufB + 8, _mm256_loadu_ps(B + 8));
		
		B += ldb;
		bufB += 16;
    }
}

void reorder_a_6(const float * A, int lda, int M, int K, float * bufA) {
    //#pragma omp parallel for
	for (int i = 0; i < M; i += 6)
    {
		//#pragma omp parallel for
        for (int k = 0; k < K; k += 4)
        {
            const float * pA = A + k;
			size_t vl = __riscv_vsetvl_e32m1(4);
			vfloat32m1_t a0 = __riscv_vle32_v_f32m1(pA + 0 * lda, vl);
            // __m128 a0 = _mm_loadu_ps(pA + 0 * lda);
			vfloat32m1_t a1 = __riscv_vle32_v_f32m1(pA + 1 * lda, vl);
			vfloat32m1_t a2 = __riscv_vle32_v_f32m1(pA + 2 * lda, vl);
			vfloat32m1_t a3 = __riscv_vle32_v_f32m1(pA + 3 * lda, vl);
			vfloat32m1_t a4 = __riscv_vle32_v_f32m1(pA + 4 * lda, vl);
			vfloat32m1_t a5 = __riscv_vle32_v_f32m1(pA + 5 * lda, vl);
            // __m128 a1 = _mm_loadu_ps(pA + 1 * lda);
            // __m128 a2 = _mm_loadu_ps(pA + 2 * lda);
            // __m128 a3 = _mm_loadu_ps(pA + 3 * lda);
            // __m128 a4 = _mm_loadu_ps(pA + 4 * lda);
            // __m128 a5 = _mm_loadu_ps(pA + 5 * lda);
			
			float mem[6][4];
			
			__riscv_vse32_v_f32m1(mem[0], a0, vl);
			__riscv_vse32_v_f32m1(mem[1], a1, vl);
			__riscv_vse32_v_f32m1(mem[2], a2, vl);
			__riscv_vse32_v_f32m1(mem[3], a3, vl);
			__riscv_vse32_v_f32m1(mem[4], a4, vl);
			__riscv_vse32_v_f32m1(mem[5], a5, vl);
			
			//#pragma omp parallel for
			for (int col = 0; col < 4; col++) {
				// #pragma omp parallel for // в 1.5 раз ухудшило
				for (int row = 0; row < 6; row++) {
					bufA[col * 6 + row] = mem[row][col];
				}
			}
			/*
            __m128 a00 = _mm_unpacklo_ps(a0, a2);
            __m128 a01 = _mm_unpacklo_ps(a1, a3);
            __m128 a10 = _mm_unpackhi_ps(a0, a2);
            __m128 a11 = _mm_unpackhi_ps(a1, a3);
            __m128 a20 = _mm_unpacklo_ps(a4, a5);
            __m128 a21 = _mm_unpackhi_ps(a4, a5);
            _mm_storeu_ps(bufA + 0, _mm_unpacklo_ps(a00, a01));
            _mm_storel_pi((__m64*)(bufA + 4), a20);
            _mm_storeu_ps(bufA + 6, _mm_unpackhi_ps(a00, a01));
            _mm_storeh_pi((__m64*)(bufA + 10), a20);
            _mm_storeu_ps(bufA + 12, _mm_unpacklo_ps(a10, a11));
            _mm_storel_pi((__m64*)(bufA + 16), a21);
            _mm_storeu_ps(bufA + 18, _mm_unpackhi_ps(a10, a11));
            _mm_storeh_pi((__m64*)(bufA + 22), a21);
			*/
            bufA += 24;
        }
        A += 6 * lda;
    }
}

void macro_v6(int M, int N, int K, const float * A, const float * B, int ldb, float * bufB, float * C, int ldc) {
    // #pragma omp parallel for // супернеправильный результат
	for (int j = 0; j < N; j += 16)
    {
        reorder_b_16(K, B + j, ldb, bufB);
		#pragma omp parallel for // это очень хорошо
        for (int i = 0; i < M; i += 6)
            micro_6x16(K, A + i*K, 1, 6, bufB, 16, C + i*ldc + j, ldc);
    }
}

void gemm_v61(int M, int N, int K, const float * A, const float * B, float * C) {
    const int L1 = 32 * 1024, L2 = 2*256*1024;
    int mK = std::min(L1 / 4 / 16, K) / 4 * 4;
    int mM = std::min(L2 / 4 / mK, M) / 6 * 6;
    buf_t bufB(16 * mK);
    buf_t bufA(mK * mM);
	// #pragma omp parallel for // супернеправильный результат
    for(int k = 0; k < K; k += mK)
    {
        int dK = std::min(K, k + mK) - k;
		// #pragma omp parallel for // супернеправильный результат
        for (int i = 0; i < M; i += mM)
        {
            int dM = std::min(M, i + mM) - i;
            if (k == 0)
                init_c(dM, N, C + i * N, N);
            reorder_a_6(A + i * K + k, K, dM, dK, bufA.p);
            macro_v6(dM, N, dK, bufA.p, B + k * N, N, bufB.p, C + i * N, N);
        }
    }
}

void macro_v5(int M, int N, int K, const float * A, int lda, 
    const float * B, int ldb, float * bufB, float * C, int ldc){
    for (int j = 0; j < N; j += 16)
    {
        reorder_b_16(K, B + j, ldb, bufB);
        for (int i = 0; i < M; i += 6)
            micro_6x16(K, A + i*lda, lda, 1, bufB, 16, C + i*ldc + j, ldc);
    }
}


void gemm_v51(int M, int N, int K, const float * A, const float * B, float * C) {
    const int L1 = 32 * 1024;
    int mK = std::min(L1 / 4 / 16, K);
    buf_t bufB(16 * mK);
    for(int k = 0; k < K; k += mK)
    {
        int dK = std::min(K, k + mK) - k;
        if(k == 0)
            init_c(M, N, C, N);
        macro_v5(M, N, dK, A + k, K, B + k*N, N, bufB.p, C, N);
    }
}


void gemm_v41(int M, int N, int K, const float * A, const float * B, float * C) {
    for (int j = 0; j < N; j += 16)
    {
        buf_t bufB(16*K);
        reorder_b_16(K, B + j, N, bufB.p);
        for (int i = 0; i < M; i += 6)
        {
            init_c(6, 16, C + i*N + j, N);
            micro_6x16(K, A + i*K, K, 1, bufB.p, 16, C + i*N + j, N);
        }
    }
}


void gemm_v31(int M, int N, int K, const float * A, const float * B, float * C) {
    for (int i = 0; i < M; i += 6)
    {
        for (int j = 0; j < N; j += 16)
        {
            init_c(6, 16, C + i*N + j, N);
            micro_6x16(K, A + i*K, K, 1, B + j, N, C + i*N + j, N);
        }
    }
}

int main() { // пока работает только когда размеры кратны 96
    int N = 32*3;
    int M = N, K = 500;
    float* A = new float[M * K];
    float* B = new float[K * N];
    float* C = new float[M * N];
	float j = 1.0;
    for (int i = 0; i < N * K; i++) {
		j += 1.0;
        A[i] = -5443.423;
        B[i] = 6345.34;
    }
	for (int i = 0; i < M * N; i++) {
		C[i] = -8;
	}

    /*for (int i = 0; i < N; ++i) {
        for (int j = 0; j < K; j++) {
            A[i * N + j] = 2;
            B[i * N + j] = 2;
        }
    }*/
	
	cout << "starting with N = " << N << ", M = " << M << ", K = " << K << '\n';
    auto start = chrono::high_resolution_clock::now();
    gemm_v51(M, N, K, A, B, C);
    auto end = chrono::high_resolution_clock::now();
    auto elapsed = chrono::duration_cast<chrono::microseconds>(end - start);
    cout << "TIME:\n";
    cout << elapsed.count() / 1000000.0<< '\n';
	
	if (false && M * N < 10000000) {
		bool ok = true;
		for (int i = 0; i < M; i++) {
			for (int j = 0; j < N; j++) {
				if (C[i*N + j] != K) {
					cout << "not ok index: " << i << " " << j << "\n";
					ok = false;
					break;
				}
			}
			if (!ok) break;
		}	
		cout << (ok ? "ok" : "not ok") << '\n';
	}
	
	
    cout << "Result matrix top-left, top-right, bottom-left, bottom-right elements:\n";
    cout << C[0] << ' ' << C[N - 1] << '\n';
	cout << C[(M - 1) * N] << " " << C[M * N - 1] << "\n";
	
	float real_first = 0.0, real_top_right = 0.0, real_bot_left = 0.0, real_bot_right = 0.0;
	for (int i = 0; i < K; i++) {
		real_first += A[i] * B[i * N];
		real_top_right += A[i] * B[(i+1) * N - 1];
		real_bot_left += A[K * (N - 1) + i] * B[i * N];
		real_bot_right += A[K * (N - 1) + i] * B[(i+1) * N - 1];
	}

	
	cout << "Real elements:\n" << real_first << " " << real_top_right << "\n";
	cout << real_bot_left << " " << real_bot_right << endl;
	cout << "Diff: " << C[0] - real_first << '\n';
	cout << "\n######\n";
	
}