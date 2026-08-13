// This program will blur an image

// To run this program:
// nvcc blur.cu -o blur
// .\blur input.jpg output.png


#include <stdio.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// BLUR_SIZE gives the number of pixels on each side (radius) of the patch
// 2*BLUR_SIZE+1 gives the total number of pixels across one dimension of the patch.
// For example, for a 3X3 patch, BLUR_SIZE is set to 1,
// whereas for a 7X7 patch, BLUR_SIZE is set to 3
#define BLUR_SIZE 1
#define CHANNELS 3

__global__
void blurKernel (unsigned char *in, unsigned char *out, int w, int h) {
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y*blockDim.y + threadIdx.y;

    if (col < w && row < h) {
        // Process each channel separately
        for (int c = 0; c < CHANNELS; c++) {
            int pixVal = 0;
            int pixels = 0;
            // Get the average of the surrounding BLUR_SIZE x BLUR_SIZE box
            for (int blurRow = -BLUR_SIZE; blurRow<BLUR_SIZE+1; ++blurRow) {
                for (int blurCol = -BLUR_SIZE; blurCol<BLUR_SIZE+1; ++blurCol) {
                    int curRow = row + blurRow;
                    int curCol = col + blurCol;

                    // Verify we have a valid image pixel
                    if (curRow>=0 && curRow < h && curCol >=0 && curCol <w) {
                        pixVal += in[(curRow*w + curCol)*CHANNELS + c];
                        pixels++; // Keep track of number of pixels in average
                    }
                }
            }
            // Write our new pixel value out
            out[(row*w + col)*CHANNELS + c] = (unsigned char)(pixVal/pixels);
        }
    }
}

void blur(unsigned char* in_h, unsigned char* out_h, int width, int height) {
    int size = width * height * CHANNELS * sizeof(unsigned char);

    // Allocate device memory
    unsigned char *in_d, *out_d;
    cudaMalloc((void**) &in_d, size);
    cudaMalloc((void**) &out_d, size);

    // Copy input to device
    cudaMemcpy(in_d, in_h, size, cudaMemcpyHostToDevice);

    // Launch kernel: 1 thread per pixel, using 2D blocks
    dim3 blockDim(16, 16);
    dim3 gridDim(ceil(width/16.0), ceil(height/16.0));
    blurKernel<<<gridDim, blockDim>>>(in_d, out_d, width, height);

    // Copy result back to host
    cudaMemcpy(out_h, out_d, size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(in_d);
    cudaFree(out_d);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <input_image> <output_image>\n", argv[0]);
        return 1;
    }

    // Load image from disk (RGB - 3 channels)
    int width, height, channels;
    unsigned char* in_h = stbi_load(argv[1], &width, &height, &channels, CHANNELS);
    if (!in_h) {
        printf("Failed to load image: %s\n", argv[1]);
        return 1;
    }
    printf("Loaded image: %dx%d\n", width, height);

    unsigned char* out_h = new unsigned char[width * height * CHANNELS];

    // Process image
    blur(in_h, out_h, width, height);

    // Save blurred image to disk (RGB - 3 channels)
    stbi_write_png(argv[2], width, height, CHANNELS, out_h, width * CHANNELS);
    printf("Saved image: %s\n", argv[2]);

    stbi_image_free(in_h);
    delete[] out_h;
    return 0;
}