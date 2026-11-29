#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <omp.h>
#include <assert.h>

// Matrix dimensions
#define M 1024
#define K 131072
#define N (M)

#ifndef THREADS
    #define THREADS 32 // Max THREAD_X is 32 since we have a maximum of 1024 threads total
#endif
#define THREAD_X (THREADS)
#define THREAD_Y (THREAD_X)
#define TOTAL_THREADS (THREAD_X * THREAD_Y)


#define NORMAL_VECTOR 0
#define NORMAL_GRID 1
#define OPTIMIZED 2
#define LIB 3
#ifndef KERNEL_OPT 
    #define KERNEL_OPT 0
#endif

#include "util_gpu.h"
#include "util.h"

// CUDA kernel for matrix multiplication
__global__ void matmul_kernel(double *A, double *B, double *C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Def rows
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Def cols
    // Check out of bounds
    if (row < M && col < N) {
        double sum = 0.0; // Sum
        // Iter over k for dot prod
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col]; // Add sum
        }
        C[row * N + col] = sum; // Store res in C
    }
}

__global__ void matmul_optimized_kernel(double *A, double *B, double *C) {
    __shared__ double As[THREAD_Y][THREAD_X]; // Shared mem for A tile
    __shared__ double Bs[THREAD_Y][THREAD_X]; // Shared mem for B tile
    int tx = threadIdx.x; // Thread X idx
    int ty = threadIdx.y; // Thread Y idx
    int row = blockIdx.y * THREAD_Y + ty; // Global row index
    int col = blockIdx.x * THREAD_X + tx; // Global col index
    double sum = 0.0; // Sum
    for (int t = 0; t < K; t += THREAD_X) {
        As[ty][tx] = A[row * K + (t + tx)]; // Load A into shared mem
        Bs[ty][tx] = B[(t + ty) * N + col]; // Load B into shared mem
        __syncthreads(); // Wait for all threads to complete 
        for (int k = 0; k < THREAD_X; k++) {
            sum += As[ty][k] * Bs[k][tx]; // Compute partial sum using shared mem tiles
        }
        __syncthreads(); // Wait for all threads to complete
    }
    C[row * N + col] = sum; // Store res in C
}

void matmul_cuda(double *A, double *B, double *C, size_t sizeA, size_t sizeB, size_t sizeC) {
    cublasHandle_t handle; cublasCreate(&handle);

    // Allocate memory on device
    double *d_A, *d_B, *d_C; // Device matrices
    cudaMalloc((void **)&d_A, sizeA);
    cudaMalloc((void **)&d_B, sizeB);
    cudaMalloc((void **)&d_C, sizeC);

    // Copy matrices from host to device
    cudaMemcpy(d_A, A, sizeA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, sizeB, cudaMemcpyHostToDevice);

    #if KERNEL_OPT<LIB
        // DEFINE BLOCK AND GRID SIZE
        #if KERNEL_OPT==NORMAL_VECTOR
            dim3 vectorBlock(TOTAL_THREADS, 1);
            dim3 vectorGrid(N/vectorBlock.x, M/vectorBlock.y);
            printf("NumBlocks: %d\n", vectorGrid.x * vectorGrid.y);
            matmul_kernel<<<vectorGrid, vectorBlock>>>(d_A, d_B, d_C);
        #elif KERNEL_OPT==NORMAL_GRID
            dim3 dimBlock(THREAD_X, THREAD_Y);
            dim3 dimGrid(N/dimBlock.x, M/dimBlock.y);
            printf("NumBlocks: %d\n", dimGrid.x * dimGrid.y);
            matmul_kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C);
        #elif KERNEL_OPT==OPTIMIZED
            dim3 dimBlock(THREAD_X, THREAD_Y);
            dim3 dimGrid(N/dimBlock.x, M/dimBlock.y);
            printf("NumBlocks: %d\n", dimGrid.x * dimGrid.y);
            matmul_optimized_kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C);
        #endif
    #elif KERNEL_OPT==LIB
        const double alpha = 1.0f;
        const double beta = 0.0f;
        cublasStatus_t status = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, d_A, M, d_B, K, &beta, d_C, M);
        check_status(status);
    #else
        printf("Invalid kernel option\n");
        exit(1);
    #endif
    cudaMemcpy(C, d_C, sizeC, cudaMemcpyDeviceToHost);
    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

// Main function
int main() {
    double *A, *B, *C;
    size_t sizeA = M * K * sizeof(double);
    size_t sizeB = K * N * sizeof(double);
    size_t sizeC = M * N * sizeof(double);
    // Allocate memory on host
    A = (double *)malloc(sizeA);
    B = (double *)malloc(sizeB);
    C = (double *)calloc(M * N, sizeof(double));

    // Initialize matrices A and B
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            #if KERNEL_OPT==3
                A[j * M + i] = (double)((i + j));
            #else
                A[i * K + j] = (double)((i + j));
            #endif
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            #if KERNEL_OPT==3
                B[j * K + i] = (double)((i + j + 1));
            #else
                B[i * N + j] = (double)((i + j + 1));
            #endif
        }
    }

    // Perform matrix multiplication on GPU
    clock_t start = clock();
    matmul_cuda(A, B, C, sizeA, sizeB, sizeC);
    clock_t end = clock();
    double time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Time: %f\n", time);
    compare_matmulf(C);


    // Free host memory
    free(A);
    free(B);
    free(C);

    return 0;
}
