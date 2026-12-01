#include <stdio.h>
#include <cuda.h>
#include <math.h>
#include <cuda_runtime.h>
#include <omp.h>

#define N 40000
#define MAX_ITER 100
#define EPSILON 1e-10

#ifndef THREADS // Theads per dimension
    #define THREADS 32 // Max THREAD_X is 32 since we have a maximum of 1024 threads total
#endif
#define THREAD_X (THREADS)
#define THREAD_Y (THREAD_X)
#define TOTAL_THREADS (THREAD_X * THREAD_Y)

#define NUM_BLOCKS ((N + THREAD_Y - 1) / THREAD_Y) // Def num blocks so it doesn't have to be typed out every time

#include "util.h"

// CUDA kernel for the Jacobi iteration
__global__ void jacobi_kernel(double *a, double *b, double *x, double *new_x, double *norm, int n) {
    // Q1(A): Each block processes multiple rows, with blockDim.x threads. Here, we are computing the dot product for each row, allowing us to parallelize the calculation both within a row and across multiple rows.
    int row = blockIdx.x * blockDim.y + threadIdx.y; // Def rows
    int col = threadIdx.x; // Def cols

    // Q1(a) Optimization 5: Allocate one shared mem element for each row instead of for each thread in order to reduce the shared memory usage.
    __shared__ double sdata[THREAD_Y];

    int threadID = threadIdx.y * blockDim.x + threadIdx.x; // Calc thread ID

    // Q1(B): Optimization 1: identify the warp lanes before divergent computation in order to use them in the warp-level reduction.
    unsigned int mask = __activemask();

    // Q1(B): Here, the private accumulation of the sum helps avoid shared variable races.
    // Q1(A): Optimization 8: We use independent accumulators to reduce the dependency chains and increase instruction-level parallelism. This changes how each individual thread accumulates its values, not how the columns are distributed across threads.
    
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    double sum3 = 0.0;
    if (row < n) {
        int stepSize = blockDim.x;
        int colPos = col;
        // Q1(A): We distribute columns across threads to parallelize computation and allow merged global memory acesses. Here, we process 4 column positions for each iteration of the loop.
        for (; colPos+3*stepSize < n;colPos+=4*stepSize) {
            int col0 = colPos;
            int col1 = colPos + stepSize;
            int col2 = colPos + 2*stepSize;
            int col3 = colPos + 3*stepSize;

            // diagonal elements are not in the dot product
            if (row != col0) {sum0 += a[row*n + col0] * x[col0];}
            if (row != col1) {sum1 += a[row*n + col1] * x[col1];}
            if (row != col2) {sum2 += a[row*n + col2] * x[col2];}
            if (row != col3) {sum3 += a[row*n + col3] * x[col3];}
        }

        // only for the rest of the columns
        for (;colPos < n;colPos += stepSize) {
                if (row != colPos) {sum0 += a[row*n + colPos] * x[colPos];}
        }
    }
    double sum = (sum0 + sum1) + (sum2 + sum3);
    double diff = 0.0; // Init diff for curr row
    
   // Q1(A): Optimization 2: Here, we reduce the partial row sums via warp-level register exchanges, removing the shared-memory accesses and block-wide synchronization that is needed for the row reduction.
   for (int offset = blockDim.x / 2; offset > 0;offset >>=1) {
    sum += __shfl_down_sync(mask, sum, offset, blockDim.x);
   }

    // Q1(B): Only the first thread of each row updates its solution, preventing multiple threads from writing to the same element, thus avoiding data races.
    if (col == 0) { 
        // Q1(B): Optimization 6: Now each row leader writes a unique shared memory address so that write-write memory races do not occur.
        if (row < n) {
        new_x[row] = (b[row] - sum) / a[row * n + row]; // Compute new value for curr row
        diff = new_x[row] - x[row]; // Compute diff between new and old values
        diff = diff * diff; // Square diff for convergence testing
        }
        sdata[threadIdx.y] = diff;
    }
    // Q1(B): Wait for all row leaders to actually write their respective squared differences to the shared memory before starting the block-level norm reduction.
    __syncthreads();

   // Q1(A): Optimization 7:Perform a warp-level reduction of the squared differences stored in shared memory in order to reduce the number of shared memory accesses. 
   // Q1(B): Only 1 thread/block updates the global norm, which prevents write contention from multiple threads.
   if (threadID < THREAD_Y) {
        double blockSum = sdata[threadID];
        unsigned int maskNorm = 0xffffffffu >> (32 - THREAD_Y);

        for (int offset = THREAD_Y / 2;offset > 0; offset >>= 1) {
            blockSum += __shfl_down_sync(maskNorm, blockSum,offset,THREAD_Y);
        }
        // Q1(B): Each block writes to a unique norm index, avoiding inter-block races without needing any sychronization operations. 
        if (threadID == 0) {
            norm[blockIdx.x] = blockSum;
        }
   }
}

void jacobi_cuda(double *a, double *b, double *x) {
    // Q1(B): Double-buffering separates the previous and updated solutions, preventing the race conditions between reads and writes and makes sure that Jacobi iteration uses only the values from the previous iteration.
    double *d_a, *d_b, *d_x, *d_new_x, *d_norm;
    double *norm, *temp_x;
    size_t size = N * N * sizeof(double);
    size_t size_vector = N * sizeof(double);
    norm = (double *)malloc(NUM_BLOCKS * sizeof(double)); // Alloc mem for norm arr on host

    cudaError_t status = cudaMalloc(&d_a, size);
    if (status != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(status));
        printf("cudaMalloc for d_a failed\n");
        exit(1);
    }

    cudaMalloc(&d_b, size_vector);
    cudaMalloc(&d_x, size_vector);
    cudaMalloc(&d_new_x, size_vector);

    cudaMalloc(&d_norm, NUM_BLOCKS * sizeof(double)); // Alloc size of norm arr on GPU

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size_vector, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, size_vector, cudaMemcpyHostToDevice);

    // Q1(A): Here, we use square thread blocks so that many threads can work together on each row while many rows are processed in parallel. The grid size is determined by the number of rows that each block handles.
    dim3 dimBlock(THREAD_X, THREAD_Y); // Def block size
    dim3 dimGrid(NUM_BLOCKS); // Def grid size
    int numBlocks = NUM_BLOCKS;

    printf("NumBlocks: %d\n", numBlocks);

    for (int iter = 0; iter < MAX_ITER; iter++) {

        jacobi_kernel<<<dimGrid, dimBlock>>>(d_a, d_b, d_x, d_new_x, d_norm, N);
        // Now after kernel launch, transfer the block-level partial norms to the CPU for final reduction --> the blocking copy also makes sure the kernel finished
        cudaMemcpy(norm, d_norm, numBlocks * sizeof(double), cudaMemcpyDeviceToHost); // Copy norms back to host
        double sum = 0.0;
        for (int i = 0; i < numBlocks; i++) {
            sum += norm[i];
        }
        double margin = sqrt(sum);
        
        // Optimization 9: Swap before checking convergence so d_x always points to the latest calculated solution

        // Q1(A): Also reuse same memory by swapping pointers instead of copying data and use the new result as the input for the next loop, thus avoiding unecessary memory copies.
        // Q1(B): Swap only after the current iteration has completely finished so that the next instruction reads the complete updated solution.
        temp_x = d_x;
        d_x = d_new_x;
        d_new_x = temp_x;

        if (margin < EPSILON) {
            printf("Converged after %d iterations.\n", iter+1);
            break;
        }

    }

    cudaMemcpy(x, d_x, size_vector, cudaMemcpyDeviceToHost);
    free(norm);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_new_x);
    cudaFree(d_norm);
}

int main() {
    double *a, *b, *x;

    // Allocate memory on the host
    a = (double *)malloc(N * N * sizeof(double));
    b = (double *)malloc(N * sizeof(double));
    x = (double *)malloc(N * sizeof(double));
   // Initialize matrix 'a' to make it diagonally dominant
    for (int i = 0; i < N; i++) {
        b[i] = i;
        x[i] = 0.0;
        for (int j = 0; j < N; j++) {
            if (i == j)
                a[i * N + j] = 1.0 + N; // Make diagonal elements significantly larger
            else
                a[i * N + j] = 1.0 / (i + j + 1); // Other elements as before
        }
    }

    // Call the CUDA Jacobi function
    clock_t start = clock();
    jacobi_cuda(a, b, x);
    clock_t end = clock();
    double time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Time: %f\n", time);
    compare_jacobi(x);

    // Free host memory
    free(a);
    free(b);
    free(x);

    return 0;
}
