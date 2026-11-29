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
    // Each block processes multiple rows, with blockDim.x threads
    // computing the dot product for each row
    int row = blockIdx.x * blockDim.y + threadIdx.y; // Def rows
    int col = threadIdx.x; // Def cols

    // shared memory for row and convergence norm reductions
    //Optimization 5: Remove: __shared__ double sdata[TOTAL_THREADS]; 
    __shared__ double sdata[THREAD_Y];

    int threadID = threadIdx.y * blockDim.x + threadIdx.x; // Calc thread ID

    // Optimization 1: identify the warp lanes before divergent computation
    unsigned int mask = __activemask();

    // private accumulation of sum helps avoid shared-variable races
    // Optimization 8: Independent Accumulators to reduce the dependency chains so we can process 4 column positions for each iteration of the loop -- changing how each individual thread accumulates its values, not how the columns are distributed across threads
    // distribute columns across threads to parallelize computation and promote merged global memory acesses
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    double sum3 = 0.0;
    if (row < n) {
        int stepSize = blockDim.x;
        int colPos = col;
        for (; j+3*step < n;j+=4*stepSize) {
            int col0 = colPos0;
            int col1 = colPos0 + stepSize;
            int col2 = colPos0 + 2*stepSize;
            int col3 = colPos0 + 3*stepSize;

            if (row != col0) {sum0 += a[row*n + col0] * x[col0];}
            if (row != col1) {sum1 += a[row*n + col1] * x[col1];}
            if (row != col2) {sum2 += a[row*n + col2] * x[col2];}
            if (row != col3) {sum3 += a[row*n + col3] * x[col3];}

            // only for the rest of the columns
            for (;j<n;j+=stepSize) {
                if (row != j) {sum0 += a[row*n + colPos] * x[colPos];}
            }
        }
        double totalSum = sum0 + sum1 + sum2 + sum3
        
        /*for (int j = col; j < n; j += blockDim.x) {
            // exclude the diagonal element in Jacobi formula
            if (row != j) {
                // Add off-diagonal elements if row isn't same as col
                sum += a[row * n + j] * x[j]; 
            }
        }*/
    }
    /*
    // store partial sums at unique shared-memory locations
    sdata[threadID] = sum; // Store thread sum in shared mem
    __syncthreads(); // Wait for all threads to complete
    
    // tree-based reduction of partial sums within each row
    // synchronization prevents threads from reading incomplete results
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) { // Perform reduction in shared memory
        if (col < stride) {
            sdata[threadID] += sdata[threadID + stride]; // Add values from other threads
        }
        __syncthreads(); // Wait for all threads to complete
    }*/
    double diff = 0.0; // Init diff for curr row
    
   // Optimization 2: Reduce the partial row sums via warp-level register exchanges, removing the shared-memory accesses and block-wide barriers
   for (int offset = blockDim.x / 2; offset > 0;offset >>=1) {
    sum += __shfl_down_sync(mask, sum, offset, blockDim.x);
   }

    // Only the first thread of each row updates its solution, preventing multiple threads from writing to the same element
    if (col == 0) { 
        // Optimization 6: Now each row leader writes a unique shared mem address so that write memory races do not occur
        if (row < n) {
        // Optimization 3: replace 'sdata[threadID]' with 'sum'
        new_x[row] = (b[row] - sum) / a[row * n + row]; // Compute new value for curr row
        diff = new_x[row] - x[row]; // Compute diff between new and old values
        diff = diff * diff; // Square diff for convergence testing
        }
        sdata[threadIdx.y] = diff;
    }
    // Wait for all row-sum threads to complete before reusing shared memory
   /*Optimization 4: remove this __syncthreads(); */

    sdata[threadID] = diff; // Store thread diff 
    __syncthreads(); // Wait for all threads to complete

    // Perform block-wide reduction in shared memory of squared differences which avoids contention from multiple threads when safely updating the global norm
    /*for (int stride = blockDim.x * blockDim.y / 2; stride > 0; stride >>= 1) {
        if (threadID < stride) {
            sdata[threadID] += sdata[threadID + stride]; // Add values from other threads
        }
        
        __syncthreads(); 
    }*/
   // Optimization 7: A single warp to reduce all squared differences using shuffle instructions - reduces the compact norm array using one warp subgroup
   if (threadID < THREAD_Y) {
        double blockSum = sdata[threadID];
        unsigned int maskNorm = 0xffffffffu >> (32 - THREAD_Y);

        for (int offset = THREAD_Y / 2;offset > 0; offset >>= 1) {
            blockSum += __shfl_down_sync(maskNorm, blockSum,THREAD_Y);
        }
        if (threadID == 0) {
            norm[blockID.x] = block_sum;
        }
   }

    // Each block writes to a unique norm index, avoiding inter-block races 
    if (threadID == 0) {
        int blockIndex = blockIdx.x; // Get index of the curr block
        norm[blockIndex] = sdata[0]; // Store reduced norm for the curr block in global mem
    }
}

void jacobi_cuda(double *a, double *b, double *x) {
    // Double-buffering separates the previous and updated solutions, preventing the race conditions between reads and writes and makes sure that Jacobi iteration uses only the values from the previous iterations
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

    // DEFINE BLOCK SIZE & SHAPE, AND GRID SIZE
    // FILL IN!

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
        // Now reuse same memory by swapping pointers instead of copying data and use the new result as the input for the next loop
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
