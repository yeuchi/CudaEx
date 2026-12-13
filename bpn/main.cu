#include <stdio.h>
#include <stdlib.h>
#include "support.h"

/*
 * Reference: C++ Neural Netowrks and Fuzzy Logic by Valluru Rao 1st edition 1993 ISBN 1-55828-298-x
 */
void deviceTrain(unsigned char* input,              // [in] array of inputs of RGB triplets
                 float *input_layer_weights, 
                 float *hidden_layer_neurons,
                 float *output_layer_weights,
                 unsigned char* expected);           // [in] array of output of RGB triplets (for now)

void deviceRun  (unsigned char* input,              // [in] array of inputs of RGB triplets
                 int width,
				 int rowSize,                        // [in] 1 row of image size
				 int height,
				 float *input_layer_weights, 
                 float *hidden_layer_neurons,
                 float *output_layer_weights,
                 unsigned char* output);
                        
/*
 * 1) ./bpn train 
 *    input: input.bmp
 *    weight: weights.raw
 *    expected: expected.bmp
 *
 * 2) ./bpn run <input_name.bmp>
 *    input: <input_name.bmp> you specify
 *    weight: weights.raw
 *    output: output.bmp
 */
int main (int argc, char *argv[])
{
    Timer timer;
    cudaError_t cuda_ret;

    // Read GPU capability ----------------------------------------------
    printf("Start...\n"); 
    startTime(&timer);

    int deviceId = 0; // Check the first GPU
    cudaDeviceProp prop;
    
    // Fetch device properties
    cudaError_t status = cudaGetDeviceProperties(&prop, deviceId);

    int maxThreadsPerBlock = prop.maxThreadsPerBlock;
    int maxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    int maxGridSize = prop.maxGridSize[0];

    // Load Files for training ----------------------------------------------
    printf("Initialize hidden layer and weights...\n"); 
    float *input_layer_weights;
    float *hidden_layer_neurons;
    float *output_layer_weights;
    int weight_size = NUM_NEURONS * NUM_PIXELS;
    input_layer_weights = (float*)malloc(weight_size * sizeof(float));
    hidden_layer_neurons = (float*)malloc(weight_size * sizeof(float));
    output_layer_weights = (float*)malloc(weight_size * sizeof(float));

    initWeights(input_layer_weights, weight_size);
    initWeights(output_layer_weights, weight_size);

    // Input / Expected output ---------------------------
    printf("Initialize input and expected output...\n"); 


    unsigned char *input;   
    unsigned char *expected;
    unsigned char *output;
    int width, height, rowSize;
    input = (unsigned char*)malloc(TOTAL_DATA_BYTE_COUNT);
    expected = (unsigned char*)malloc(TOTAL_DATA_BYTE_COUNT);
    generateRGBData(input);
    generateRGBData(expected);
    //int width, height, rowSize, dataSize;

    // Launch kernel using standard sgemm interface ---------------------------
    printf("train...\n"); fflush(stdout);

    if(argc < 2) {
        deviceTrain(input, 
                    input_layer_weights, 
                    hidden_layer_neurons,
                    output_layer_weights,
                    expected);
    }
    else {
        deviceTrain(input, 
                    input_layer_weights, 
                    hidden_layer_neurons,
                    output_layer_weights,
                    expected);
        free(input);
        
        input = readBmp(&width, &height, &rowSize, argv[1]);
        output = (unsigned char*)malloc(height*rowSize);

        printf("process image...\n"); fflush(stdout);

        deviceRun(  input, 
                    width,
                    height,
                    rowSize,
                    input_layer_weights, 
                    hidden_layer_neurons,
                    output_layer_weights,
                    output); 
                
        cudaDeviceSynchronize();

        writeBmp("processed.bmp", output, width, height, rowSize);
    }

	if(cuda_ret != cudaSuccess) FATAL("Unable to launch kernel");
    stopTime(&timer); printf("%f s\n", elapsedTime(timer));

    // Free memory ------------------------------------------------------------

    // free(input_layer_weights);
    // free(output_layer_weights);
    // free(hidden_layer_neurons);
    // free(input);
    //free(output);
    //free(expected);
    return 0;
}

