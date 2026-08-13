// errorhandle.cu is the same as ch2.cu but with error handling added
// We check for errors after each CUDA call

// To run this program:
// nvcc errorhandle.cu -o errorhandle
// ./errorhandle./

#include <stdio.h>

__global__
void vecAddKernel(float* A, float* B, float* C, int n) {
    // i is the unique global index for this thread across all blocks
    // i is calculated by finding the thread's index in the block 

    // (blockDim) size of block * (blockIdx) block index + (threadIdx) thread index in block
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    // i isn't incremented like a loop because it does ALL THREADS in PARALLEL
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

void vecAdd(float* A_h, float* B_h, float* C_h, int n) {
    float *A_d, *B_d, *C_d;
    int size = n * sizeof(float);

    // Note: device memory is GPU memory, host memory is CPU memory

    // HOST code allocates space in the device global memory for the data objects
    cudaError_t err = cudaMalloc((void **) &A_d, size);
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }
    err = cudaMalloc((void **) &B_d, size);
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }
    err = cudaMalloc((void **) &C_d, size);
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }

    // HOST code copies the data from the host memory to the device global memory
    err = cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }
    err = cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }

    // HOST code launches the kernel (sets grid and thread block dimensions via execution configuration parameters)
    // There are 2000??? threads in each block
    // There are ceil(n/256.0) blocks in the grid

     
    /* ** IMPORTANT ** 
    Notice how we want 2000 threads, but we get an error when we try to launch 2000,
    because we only have the GPU's maximum of 1024 threads per block.
    So CUDA fails to launch the kernel and returns an error.
    If we didn't have error handling, C_d will just stay as a bunch of 0s.
    */ 

    vecAddKernel<<<ceil(n/256.0), 2000>>>(A_d, B_d, C_d, n);
    err = cudaGetLastError();
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }

    // HOST code copies the data from the device global memory to the host memory
    err = cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(EXIT_FAILURE); }

    // Frees the memory for A_d, B_d, C_d, from the global DEVICE memory
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}

int main() {
    int n = 1024;
    float *A = new float[n], *B = new float[n], *C = new float[n];

    // A = [0, 1, 2, ... , 1023]
    // B = [0, 2, 4, ... , 2046]
    for (int i = 0; i < n; i++) { A[i] = i; B[i] = i * 2.0f; }

    vecAdd(A, B, C, n);
    // C should be = [0, 3, ... , 3069]

    printf("C[0] = %f, C[1] = %f, C[n-1] = %f\n", C[0], C[1], C[n-1]);

    delete[] A; delete[] B; delete[] C;
    return 0;
}
