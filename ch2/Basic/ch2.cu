// ch2.cu is a program that showcases adding 2 vectors together usin parallel programming with CUDA
// To run this program:
// nvcc ch2.cu -o ch2
// ./ch2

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
    cudaMalloc((void **) &A_d, size);
    cudaMalloc((void **) &B_d, size);
    cudaMalloc((void **) &C_d, size);

    // HOST code copies the data from the host memory to the device global memory
    cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);

    // HOST code launches the kernel (sets grid and thread block dimensions via execution configuration parameters)
    // There are 256 threads in each block
    // There are ceil(n/256.0) blocks in the grid
    vecAddKernel<<<ceil(n/256.0), 256>>>(A_d, B_d, C_d, n);

    // HOST code copies the data from the device global memory to the host memory
    cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost);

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
