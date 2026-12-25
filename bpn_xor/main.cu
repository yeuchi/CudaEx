#include <stdio.h>
#include <stdlib.h>
#include "support.h"

/*
 * Example xor_backprop.cu
 */
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Device activation helpers
__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float sigmoid_derivative(float activated_x) {
    return activated_x * (1.0f - activated_x);
}

__device__ float requant(float value) {
    if(value < 0) {
        return 0;
    }
    else if (value > 1) {
        return 1;
    }
    else {
        return value;
    }
}

// ---------------------------------------------------------------------------
// 1. FORWARD PASS: Z = X * W + b, A = sigmoid(Z)
//    X: [B, In], 
//    W: [In, Out], 
//    b: [Out], 
//    A: [B, Out]
// ---------------------------------------------------------------------------
__global__ void forward_train_sigmoid(const float* __restrict__ X,     // inputs
                                       const float* __restrict__ W,     // weights  
                                       const float* __restrict__ b,     // hidden layer 4
                                       float* __restrict__ A,           // output
                                       int B,       // number of inputs 10
                                       int In,      // input size 3
                                       int Out) {   // output size 3
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Neuron index (Out)
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Sample index (B)

    if (row < B && col < Out) {
        float sum = b[col];
        for (int k = 0; k < In; ++k) {
            sum += X[row * In + k] * W[k * Out + col];
        }
        A[row * Out + col] = sigmoid(sum);
    }
}

// ---------------------------------------------------------------------------
// 1. FORWARD PASS: input and output pixel data (unsigned char 0-255) instead of float
//    Use this to process images after training 
//    Same logic as above but different type and size
// ---------------------------------------------------------------------------
__global__ void forward_image_proc_step1(   unsigned char * input,
                                            const float* __restrict__ weights,     // weights  
                                            const float* __restrict__ hidden,     // hidden layer 4
                                            float* __restrict__ A,           // output
                                            int INPUT_SIZE,      // input size 3
                                            int OUTPUT_SIZE,    // output size 3
                                            int input_size) {   
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Neuron index (OUTPUT_SIZE)
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Sample index (PIXEL_COUNT)

    if (row * INPUT_SIZE < (input_size-3) && col < OUTPUT_SIZE) {
        float sum = hidden[col];
        for (int k = 0; k < INPUT_SIZE; ++k) {
            sum += (float)input[row * INPUT_SIZE + k]/255.0 * weights[k * OUTPUT_SIZE + col];
        }
        A[row * OUTPUT_SIZE + col] = sigmoid(sum);
    }
}

__global__ void forward_image_proc_step2( float* __restrict__ input,
                                            const float* __restrict__ weights,     // weights  
                                            const float* __restrict__ hidden,     // hidden layer 4
                                            unsigned char *  output,           // output
                                            int HIDDEN_SIZE,      // hidden layer size 4
                                            int OUTPUT_SIZE,    // output size 3
                                            int INPUT_ARRAY_LEN) {   
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Neuron index (OUTPUT_SIZE)
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Sample index (PIXEL_COUNT)

    if (row * HIDDEN_SIZE < (INPUT_ARRAY_LEN*HIDDEN_SIZE/OUTPUT_SIZE) && col < OUTPUT_SIZE) {
        float sum = hidden[col];
        for (int k = 0; k < HIDDEN_SIZE; ++k) {
            sum += input[row * HIDDEN_SIZE + k]* weights[k * OUTPUT_SIZE + col];
        }
        output[row * OUTPUT_SIZE + col] = (unsigned char)(requant(sigmoid(sum))*255.0);
    }
}

// ---------------------------------------------------------------------------
// 2. OUTPUT LAYER DELTA (MSE Loss + Sigmoid)
//    dZ = (A - Y) * sigmoid'(A)
//    A, Y, dZ: [B, Out]
// ---------------------------------------------------------------------------
__global__ void compute_output_delta(const float* __restrict__ A,
                                     const float* __restrict__ Y,
                                     float* __restrict__ dZ,
                                     int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float err = A[idx] - Y[idx];
        dZ[idx] = err * sigmoid_derivative(A[idx]);
    }
}

// ---------------------------------------------------------------------------
// 3. HIDDEN LAYER DELTA: dZ1 = (dZ2 * W2^T) * sigmoid'(A1)
//    dZ2: [B, Out], W2: [Hid, Out], A1: [B, Hid], dZ1: [B, Hid]
// ---------------------------------------------------------------------------
__global__ void compute_hidden_delta(const float* __restrict__ dZ2,
                                     const float* __restrict__ W2,
                                     const float* __restrict__ A1,
                                     float* __restrict__ dZ1,
                                     int B, int Hid, int Out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Hidden neuron (Hid)
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Sample index (B)

    if (row < B && col < Hid) {
        float sum = 0.0f;
        for (int k = 0; k < Out; ++k) {
            // W2 is [Hid, Out], so W2^T[k, col] == W2[col * Out + k]
            sum += dZ2[row * Out + k] * W2[col * Out + k];
        }
        dZ1[row * Hid + col] = sum * sigmoid_derivative(A1[row * Hid + col]);
    }
}

// ---------------------------------------------------------------------------
// 4. WEIGHT UPDATE (SGD): W -= lr * (1/B) * (X^T * dZ)
//    X: [B, In], dZ: [B, Out], W: [In, Out]
// ---------------------------------------------------------------------------
__global__ void update_weights(const float* __restrict__ X,
                               const float* __restrict__ dZ,
                               float* __restrict__ W,
                               int B, int In, int Out, float lr) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Out
    int row = blockIdx.y * blockDim.y + threadIdx.y; // In

    if (row < In && col < Out) {
        float grad = 0.0f;
        for (int b = 0; b < B; ++b) {
            // X^T[row, b] == X[b * In + row]
            grad += X[b * In + row] * dZ[b * Out + col];
        }
        W[row * Out + col] -= lr * (grad / static_cast<float>(B));
    }
}

// ---------------------------------------------------------------------------
// 5. BIAS UPDATE (SGD): b -= lr * (1/B) * sum_rows(dZ)
//    dZ: [B, Out], b: [Out]
// ---------------------------------------------------------------------------
__global__ void update_biases(const float* __restrict__ dZ,
                              float* __restrict__ b,
                              int B, int Out, float lr) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Out
    if (col < Out) {
        float grad = 0.0f;
        for (int i = 0; i < B; ++i) {
            grad += dZ[i * Out + col];
        }
        b[col] -= lr * (grad / static_cast<float>(B));
    }
                              }

int main (int argc, char *argv[])
{
    if(argc != 2)
    {
        printf("Usage: %s maxres.bmp \n",
               argv[0]);
        return 1;
    }

    /*
    Example Command Line
    This is just for copy paste ease

    ./doublebuf ../input_images/maxres.bmp 
    */

    Timer timer;
    printf("Train...\n"); 
    startTime(&timer);

    // Network dimensions: 2 -> 4 -> 1 (Batch size = 4)
    const int STEP = 5;
    const int B = STEP * STEP * STEP;
    const int IN = 3;
    const int HID = 4;
    const int OUT = 3;
    const float lr = 1.0f;
    const int epochs = 5000;

    // training set -> input
    float *h_X = (float*)malloc(sizeof(float)*B * IN);

    // training set -> expected output
    float *h_Y = (float*)malloc(sizeof(float)*B * OUT);
	srand ((unsigned) time (NULL));								// seed for random #

    /* 
     * Identity training data set for input and output
     * After trainining the result should be near identical
     */
    // initial identity volume of RGB grid data
    int i = 0;
    for (int r = 0; r < STEP; r ++)
	{
        for (int g = 0; g < STEP; g ++)
        {
            for (int b = 0; b < STEP; b ++)
            {
                h_X[i] = h_Y[i] = (float)r/(float)STEP;
                i++;
                h_X[i] = h_Y[i] = (float)g/(float)STEP;
                i++;
                h_X[i] = h_Y[i] = (float)b/(float)STEP;
                i++;
            }
        }
	}

    // Host weights & biases (initialized deterministically for reproducibility)
    float *h_W1 = (float*)malloc(sizeof(float)*IN * HID);
    float *h_W2 = (float*)malloc(sizeof(float)*OUT * HID);
    for(int i=0; i< IN * HID; i++ ){
        h_W1[i] = (float) rand() / (float)RAND_MAX * (float)0.001;
        h_W2[i] = (float) rand() / (float)RAND_MAX * (float)0.001;
    }

    float *h_b1 = (float*)malloc(sizeof(float)*HID);
    for(int j=0; i< HID; i++ ){
        h_b1[j] = (float) rand() / (float)RAND_MAX * (float)0.001;
    }

    float *h_b2 = (float*)malloc(sizeof(float)*OUT);
    for(int k=0; k< OUT; k++ ){
        h_b2[k] = (float) rand() / (float)RAND_MAX * (float)0.001;
    }

    // Device allocations
    float *d_X, *d_Y, *d_W1, *d_b1, *d_A1, *d_W2, *d_b2, *d_A2, *d_dZ1, *d_dZ2;
    CUDA_CHECK(cudaMalloc(&d_X,   B * IN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y,   B * OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W1,  IN * HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b1,  HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A1,  B * HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W2,  HID * OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2,  OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A2,  B * OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dZ1, B * HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dZ2, B * OUT * sizeof(float)));

    // Copy inputs and initial parameters to GPU
    CUDA_CHECK(cudaMemcpy(d_X,  h_X,  B * IN * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y,  h_Y,  B * OUT * sizeof(float),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1, h_W1, IN * HID * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1, HID * sizeof(float),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2, HID * OUT * sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2, OUT * sizeof(float),      cudaMemcpyHostToDevice));

    // 2D thread block configuration
    dim3 block2D(16, 16);
    dim3 grid_fwd1((HID + 15) / 16, (B + 15) / 16);
    dim3 grid_fwd2((OUT + 15) / 16, (B + 15) / 16);
    dim3 grid_hid_delta((HID + 15) / 16, (B + 15) / 16);
    dim3 grid_upd_W2((OUT + 15) / 16, (HID + 15) / 16);
    dim3 grid_upd_W1((HID + 15) / 16, (IN + 15) / 16);

    // Training loop
    for (int epoch = 0; epoch < epochs; ++epoch) {
        // 1. Forward pass
        forward_train_sigmoid<<<grid_fwd1, block2D>>>(d_X, d_W1, d_b1, d_A1, B, IN, HID);
        forward_train_sigmoid<<<grid_fwd2, block2D>>>(d_A1, d_W2, d_b2, d_A2, B, HID, OUT);

        // 2. Backward pass (compute layer deltas)
        compute_output_delta<<<1, B * OUT>>>(d_A2, d_Y, d_dZ2, B * OUT);
        compute_hidden_delta<<<grid_hid_delta, block2D>>>(d_dZ2, d_W2, d_A1, d_dZ1, B, HID, OUT);

        // 3. Parameter updates (gradient descent)
        update_weights<<<grid_upd_W2, block2D>>>(d_A1, d_dZ2, d_W2, B, HID, OUT, lr);
        update_biases<<<1, OUT>>>(d_dZ2, d_b2, B, OUT, lr);

        update_weights<<<grid_upd_W1, block2D>>>(d_X, d_dZ1, d_W1, B, IN, HID, lr);
        update_biases<<<1, HID>>>(d_dZ1, d_b1, B, HID, lr);
    }

    // Retrieve and print final predictions
    float h_out[B * OUT];
    CUDA_CHECK(cudaMemcpy(h_out, d_A2, B * OUT * sizeof(float), cudaMemcpyDeviceToHost));

    printf("XOR Predictions after %d epochs:\n", epochs);
    for (int i = 0; i < B; ++i) {
        float error = (abs(h_X[i * IN] - h_out[i*OUT]) + abs(h_X[i * IN+1] - h_out[i*OUT+1]) + abs(h_X[i * IN+2] - h_out[i*OUT+2]))/3.0*100.0;
        printf("Input: [%.4f  %.4f %.4f] -> Error: %.4f %% | Predicted: %.4f  %.4f %.4f\n",
               h_X[i * IN], h_X[i * IN + 1], h_X[i * IN + 2], error, h_out[i*OUT], h_out[i*OUT+1], h_out[i*OUT+2]);

        // printf("Input: [%.4f  %.4f %.4f] -> Target: %.4f  %.4f %.4f | Predicted: %.4f  %.4f %.4f\n",
        //        h_X[i * IN], h_X[i * IN + 1], h_X[i * IN + 2], h_Y[i*OUT], h_Y[i*OUT+1], h_Y[i*OUT+2], h_out[i*OUT], h_out[i*OUT+1], h_out[i*OUT+2]);
    }

    cudaFree(d_X);
    cudaFree(d_A1);
    cudaFree(d_A2);

    stopTime(&timer); printf("Train time: %f s\n", elapsedTime(timer));

    printf("Process Image...\n"); 
    startTime(&timer);

    int width, height, rowSize;
    unsigned char *input = readBmp(&width, &height, &rowSize, argv[1]);
    unsigned char *output = (unsigned char*)malloc(height*rowSize);

    // Read GPU capability ----------------------------------------------

    unsigned char *d_input, *d_output;

    CUDA_CHECK(cudaMalloc(&d_input,   height*rowSize));
    CUDA_CHECK(cudaMalloc(&d_A1,  height*rowSize * HID/OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output,  height*rowSize));

    CUDA_CHECK(cudaMemcpy(d_input,  input,  height*rowSize,   cudaMemcpyHostToDevice));

    /*
     * TODO inject dimensions 
    */
    dim3 block(16, 16);
    dim3 grid((HID + 15) / 16, (rowSize/3*height + 15) / 16);
    forward_image_proc_step1<<<grid, block>>>(d_input, d_W1, d_b1, d_A1, IN, HID, rowSize* height);
    forward_image_proc_step2<<<grid, block>>>(d_A1, d_W2, d_b2, d_output, HID, OUT,  rowSize* height);

    CUDA_CHECK(cudaMemcpy(output, d_output, height*rowSize, cudaMemcpyDeviceToHost));

    writeBmp("processed.bmp", output, width, height, rowSize);

    // Cleanup
    cudaFree(d_input);  
    cudaFree(d_Y);

    cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_A1);
    cudaFree(d_output);
    cudaFree(d_W2); cudaFree(d_b2); 
    cudaFree(d_dZ1); cudaFree(d_dZ2);

    cudaFree(input);
    cudaFree(output);

    stopTime(&timer); printf("Elapsed time: %f s\n", elapsedTime(timer));
    return 0;
}

