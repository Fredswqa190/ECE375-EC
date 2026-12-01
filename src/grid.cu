#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <omp.h>

#define WIDTH 2500
#define HEIGHT (WIDTH)
#define CONVERGENCE_THRESHOLD 0.05

#ifndef THREADS
    #define THREADS 32 // Max THREAD_X is 32 since we have a maximum of 1024 threads total
#endif
#define THREAD_X (THREADS)
#define THREAD_Y (THREAD_X)
#define TOTAL_THREADS (THREAD_X * THREAD_Y)

#include "util.h"

// Calculate the new temperature by averaging current grid point and its 4 neighbors
__device__ double calc_new_value(double current, double north, double south, double east, double west) {
    return 0.20 * (current + north + south + east + west);
}


__global__ void updateGridKernel(double *grid, double *tempGrid, int width, int height, double *blockMaxDiff) {
    // Q1(A): Assign each thread to 1 grid point using 2D thread block, matching the structure of the grid and allowing many grid points to updated in parallel.
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Def rows
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Def cols

    // Keep track of temperature change for each thread; threads that are outside of the interior part contribute 0 to the reduction
    double maxDiff = 0.0; // maxDiff tracker
    // Update interior grid points only because boundary temperatures are fixed throughout
    if (row > 0 && row < height-1 && col > 0 && col < width-1) {

        // Q1(A): Each thread reads its own grid point along with its 4 neighboring points. Then, threads working on consecutive columns will access nearby memory locations. This helps with data locality and memory coalescing such that memory accesses can be combined into 1 single memory transaction.
        double current = grid[row * width + col]; // Find current val
        double north = grid[(row-1) * width + col]; // Find upper neighbor
        double south = grid[(row+1) * width + col]; // Find lower neighbor
        double east = grid[row * width + col+1]; // Find right neighbor
        double west = grid[row * width + col-1]; // Find left neighbor
        double newValue = calc_new_value(current, north, south, east, west); // Compute new val

        // Q1(B): We use 2 separate grids to prevent data race conditions. Threads read values from the original grid, and then write their updated values to the temporary second grid. Updating the original grid directly could cause some other threads to end up reading values that have already been updated. Also, each thread writes to a different grid location.
        tempGrid[row * width + col] = newValue; // Store new val in temp
        maxDiff = fmax(maxDiff, fabs(newValue - current)); // Update maxDiff
    }
    // Q1(A): Use shared memory to find the maximum temperature change within each block instead of having every thread compete to update just a single global maximum.
    __shared__ double sdata[TOTAL_THREADS]; // Shared mem for block wise reduction
    int threadID = threadIdx.y * blockDim.x + threadIdx.x; // convert 2D thread indices into signle index

    // Q1(B): Each thread stores its difference in a separate shared mem location, which avoids any conflicting writes.
    sdata[threadID] = maxDiff; // Store thread's maxDiff in shared mem

    __syncthreads(); // Wait for all threads to write to shared mem

    // Q1(A): Perform a parallel reduction in order to find the max difference in the block. The number of active threads is reduced by half at each step, which makes the reduction more efficient that just check each value sequentially.
    for (int stride = blockDim.x * blockDim.y / 2; stride > 0; stride >>= 1) {
        if (threadID < stride) {
            sdata[threadID] = fmax(sdata[threadID], sdata[threadID + stride]); // Update maxDiff in shared mem
        }
        // Q1(B): We wait for all the threads to finish the current reduction step before starting the next one, which prevents the threads from reading values that have not finished being updated.
        __syncthreads(); 
    }

    // Q1(B): Only 1 thread from each block writes the actual final maximum to global memory. Each block has its own index, so in that way, different blocks cannot overwrite each other's results, which avoids the need for global synchronization.
    if (threadID == 0) {
        int blockIndex = blockIdx.y * gridDim.x + blockIdx.x; // Compute idx of curr block
        blockMaxDiff[blockIndex] = sdata[0]; // Store maxDiff in global mem
    }

}

// Initialize the grid with the starting and fixed boundary temperatures in rows & columns.
void init_grid(double * grid, double * tempGrid) {
    // Set the entire interior part of the grid to 10°C first.
    for (int i = 1; i < HEIGHT-1; i++) {
        for (int j = 1; j < WIDTH-1; j++) grid[i * WIDTH + j] = 10.0f;
    }
    for (int j = 0; j < WIDTH; j++) {grid[j] = 150.0f; tempGrid[j] = 150.0f;} // Set the top row to 150°C.
    for (int j = 0; j < WIDTH; j++) {grid[(HEIGHT-1)*WIDTH + j] = 150.0f; tempGrid[(HEIGHT-1)*WIDTH + j] = 150.0f;} // Set the bottom row to 150°C.
    for (int i = 0; i < HEIGHT; i++) {grid[i*WIDTH] = 70.0f; tempGrid[i*WIDTH] = 70.0f;} // Set the left column to 70°C.
    for (int i = 0; i < HEIGHT; i++) {grid[i*WIDTH + WIDTH-1] = 70.0f; tempGrid[i*WIDTH + WIDTH-1] = 70.0f;} // Set the right column to 70°C.
}

int grid_cuda(double * grid, double * tempGrid) {
    double *d_grid, *d_tempGrid, *d_blockMaxDiff;
    size_t size = WIDTH * HEIGHT * sizeof(double);
    // Allocate memory on device for original and temporary grids
    cudaMalloc(&d_grid, size);
    cudaMalloc(&d_tempGrid, size);
    // Copy grid to device
    cudaMemcpy(d_grid, grid, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tempGrid, tempGrid, size, cudaMemcpyHostToDevice);

    // Q1(A): Use square thread blocks since the grid is 2D and each point depends on nearby points, which helps keep neighboring calculations closer together.
    dim3 blockSize(THREAD_X, THREAD_Y); // Keep it Square!

    // Rounding up the number of block such that the entire grid is covered regardless of whether dimensions are not divisible by thread block dimensions
    dim3 numBlocks((WIDTH + THREAD_X - 1) / THREAD_X, (HEIGHT + THREAD_Y - 1) / THREAD_Y); // Solve for number of blocks by dividing grid dims by thread count
    
    int total_blocks = numBlocks.x * numBlocks.y;
    printf("NumBlocks: %d\n", total_blocks);
    
    // Allocate memory for block-wise maximum differences
    cudaMalloc(&d_blockMaxDiff, total_blocks * sizeof(double));

    double * hostBlockMaxDiff = (double *)malloc(total_blocks * sizeof(double)); // Alloc mem for host block maxDiff
    double hostMaxDiff;
    int iterations = 0;
    do {
        // Launch the kernel - update all grid points and claculate max temp change for each block
        updateGridKernel<<<numBlocks, blockSize>>>(d_grid, d_tempGrid, WIDTH, HEIGHT, d_blockMaxDiff);

        // Q1(B): We wait for all the blocks to finish updating the grid and calculating their maximum differences before continuing on with the convergence check.
        cudaDeviceSynchronize();

        // Q1(A): Copy only the maximum difference from each block instead of simply transferring the entire grid back to the host. This helps decrease the amount of data transferred in 1 iteration.
        cudaMemcpy(hostBlockMaxDiff, d_blockMaxDiff, total_blocks * sizeof(double), cudaMemcpyDeviceToHost);

        // Calculate the global maxDiff on the host side - using the separate block maximums avoids having all the GPU threads compete to update a global value
        hostMaxDiff = 0.0;
        for (int i = 0; i < total_blocks; i++) {
            if (hostBlockMaxDiff[i] > hostMaxDiff) {
                hostMaxDiff = hostBlockMaxDiff[i];
            }
        }
        // Q1(B): Swap the pointers of d_grid and d_tempGrid for the next iteration after all the threads have finished the current iteration. The updated grid becomes the input for the next iteration, so then all the threads read consistent values. Also, swapping the pointers prevents copying the entire grid.
        double* swap = d_grid; d_grid = d_tempGrid; d_tempGrid = swap;
        iterations++;
        //printf("Iteration %d: maxDiff = %f\n", iterations, hostMaxDiff);
    } while (hostMaxDiff >= CONVERGENCE_THRESHOLD); // keep going until the max temperature change falls below the convergence thresholds

    // Copy grid back to host
    cudaMemcpy(grid, d_grid, size, cudaMemcpyDeviceToHost);
    
    // Free device memory
    cudaFree(d_grid);
    cudaFree(d_tempGrid);
    cudaFree(d_blockMaxDiff);

    // Free host memory
    free(hostBlockMaxDiff);
    return iterations;
}

int main() {
    double * grid = (double *)malloc(WIDTH * HEIGHT * sizeof(double));
    double * tempGrid = (double *)malloc(WIDTH * HEIGHT * sizeof(double));
    init_grid(grid,tempGrid);

    // Call the CUDA Jacobi function
    clock_t start = clock();
    int iterations = grid_cuda(grid, tempGrid);
    clock_t end = clock();
    double time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Time: %f\n", time);
    printf("Convergence achieved after %d iterations.\n", iterations);

    compare_grid(grid);

    // Free memory
    free(grid);
    free(tempGrid);
    return 0;
}
