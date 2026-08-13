// This program will implement colorToGrayscaleConversion on a real image
// To run this program:
// nvcc ch3_1.cu -o ch3_1
// .\ch3_1 input.jpg output.png

// The input image is encoded as unsigned chars [0, 255]
// Each pixel is 3 consecutive chars for the 3 channels (RGB)

#include <stdio.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CHANNELS 3

__global__
void colorToGrayscaleConversion(unsigned char* Pout, unsigned char* Pin, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        int grayOffset = row * width + col;

        int rgbOffset = grayOffset * CHANNELS;
        unsigned char r = Pin[rgbOffset];       // Red value
        unsigned char g = Pin[rgbOffset + 1];   // Green value
        unsigned char b = Pin[rgbOffset + 2];   // Blue value

        Pout[grayOffset] = 0.21f*r + 0.71f*g + 0.07f*b;
    }
}

void colorToGrayscale(unsigned char* Pin_h, unsigned char* Pout_h, int width, int height) {
    int rgbSize  = width * height * CHANNELS * sizeof(unsigned char);
    int graySize = width * height * sizeof(unsigned char);

    // Allocate device memory
    unsigned char *Pin_d, *Pout_d;
    cudaMalloc((void**) &Pin_d,  rgbSize);
    cudaMalloc((void**) &Pout_d, graySize);

    // Copy input image to device
    cudaMemcpy(Pin_d, Pin_h, rgbSize, cudaMemcpyHostToDevice);

    // Launch kernel: 1 thread per pixel, using 2D blocks
    dim3 blockDim(16, 16);
    dim3 gridDim(ceil(width/16.0), ceil(height/16.0));
    colorToGrayscaleConversion<<<gridDim, blockDim>>>(Pout_d, Pin_d, width, height);

    // Copy grayscale result back to host
    cudaMemcpy(Pout_h, Pout_d, graySize, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(Pin_d);
    cudaFree(Pout_d);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <input_image> <output_image>\n", argv[0]);
        return 1;
    }

    // Load image from disk (forces 3 channels = RGB)
    int width, height, channels;
    unsigned char* Pin_h = stbi_load(argv[1], &width, &height, &channels, CHANNELS);
    if (!Pin_h) {
        printf("Failed to load image: %s\n", argv[1]);
        return 1;
    }
    printf("Loaded image: %dx%d\n", width, height);

    unsigned char* Pout_h = new unsigned char[width * height];

    // Process image
    colorToGrayscale(Pin_h, Pout_h, width, height);

    // Save grayscale image to disk (1 channel)
    stbi_write_png(argv[2], width, height, 1, Pout_h, width);
    printf("Saved grayscale image: %s\n", argv[2]);

    stbi_image_free(Pin_h);
    delete[] Pout_h;
    return 0;
}
