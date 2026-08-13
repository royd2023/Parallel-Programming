// This program will implement colorToGrayscaleConversion

/* 
How this works is right now it takes in a "picture" that
is 4x4 pixels all the same color using RGB and converts it all'
to one color and prints it out.
*/

// To run this program:
// nvcc ch3.cu -o ch3
// ./ch3

#include <stdio.h>

#define CHANNELS 3

// The input image is encoded as unsigned chars [0, 255]
// Each pixel is 3 consecutive chars for the 3 channels (RGB)
__global__
void colorToGrayscaleConversion(unsigned char* Pout, unsigned char* Pin, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col < width && row < height) {
        // Get 1D offset for the grayscale image
        int grayOffset = row*width + col;

        // Can think that the RGB image has more CHANNEL (in this case 3) times 
        // more columns than the gray scale image
        int rgbOffset = grayOffset*CHANNELS;
        unsigned char r = Pin[rgbOffset];       // Red value
        unsigned char g = Pin[rgbOffset + 1];   // Green value
        unsigned char b = Pin[rgbOffset + 2];   // Blue value

        // Performs the gray-scaling conversion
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

    // Copy input to device
    cudaMemcpy(Pin_d, Pin_h, rgbSize, cudaMemcpyHostToDevice);

    // Launch kernel: 1 thread per pixel, using 2D blocks
    dim3 blockDim(16, 16);
    dim3 gridDim(ceil(width/16.0), ceil(height/16.0));
    colorToGrayscaleConversion<<<gridDim, blockDim>>>(Pout_d, Pin_d, width, height);

    // Copy result back to host
    cudaMemcpy(Pout_h, Pout_d, graySize, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(Pin_d);
    cudaFree(Pout_d);
}

int main() {
    int width = 4, height = 4;

    // Create a simple test image: all same-colored pixels (255, 240, 167)
    unsigned char *Pin_h  = new unsigned char[width * height * CHANNELS];
    unsigned char *Pout_h = new unsigned char[width * height];

    for (int i = 0; i < width * height; i++) {
        Pin_h[i * CHANNELS]     = 255; // R
        Pin_h[i * CHANNELS + 1] = 240;   // G
        Pin_h[i * CHANNELS + 2] = 167;   // B
    }

    // Print original RGB values
    printf("\nOriginal RGB values (R, G, B):\n");
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            int rgbOffset = (row * width + col) * CHANNELS;
            printf("(%3d, %3d, %3d) ", Pin_h[rgbOffset], Pin_h[rgbOffset+1], Pin_h[rgbOffset+2]);
        }
        printf("\n");
    }

    // Process image
    colorToGrayscale(Pin_h, Pout_h, width, height);

    // Print grayscale values
    printf("Grayscale values:\n");
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            printf("%3d ", Pout_h[row * width + col]);
        }
        printf("\n");
    }

    delete[] Pin_h;
    delete[] Pout_h;
    return 0;
}
