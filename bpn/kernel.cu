#include <stdio.h>
#include <stdlib.h>
#include "support.h"

float LEARNING_RATE = .8;
int FUNC = 1;

void forwardPropagation(unsigned char *input,
                        float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
						int index);

void findErrors(	float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
                        unsigned char *expected,
						int index,
						float *input_errors,
						float *output_errors);

void backPropagation(unsigned char *input,
					float *input_weights,
					float *hiddenLayer,
					float *output_weights,
					float *input_errors,
					float *output_errors);

unsigned char quantize(float value);
float absol(double value);
float Lin_func(double out);
float Sig_func(double out);

/*
 * GPU Kernel function
 * - do octree lookup ?
 * - do BPN ?
 * - do Matrix or other math on pixel 
 */
__global__ void kernel(unsigned char* src_lut,              // [in] source look up table
                        unsigned char* des_lut,             // [in] destination look up table
                        int lut_size,                       // [in] look up table size
                        unsigned char* image,               // [in/out] image pixels
                        int width,                          // [in] image width
                        int height,                         // [in] image height
                        int rowSize)                        // [in] 1 row of image size
{
    int i = blockDim.x * blockIdx.x + threadIdx.x * 3; 

    /*
     * Don't need src_lut if it is uniform 
     */
    if(i < (height * rowSize - 2)) {

        if(image[i] != 0 && image[i+1] != 0 && image[i+2] != 0) {
            unsigned char r = (unsigned char)(((float)image[i]*(float)25/(float)255));
            unsigned char g = (unsigned char)(((float)image[i+1]*(float)25/(float)255));
            unsigned char b = (unsigned char)(((float)image[i+2]*(float)25/(float)255));

            // calculate index into lut
            int j = (r * 25 * 25 + g * 25 + b) * 3;
            j = (j>=lut_size-3)? lut_size-3:j;

            unsigned char rr = des_lut[j]<=25?des_lut[j]:25;
            unsigned char gg = des_lut[j+1]<=25?des_lut[j+1]:25;
            unsigned char bb = des_lut[j+2]<=25?des_lut[j+2]:25;

            //printf("i:%d r:%d g:%d b%d j:%d rr:%d gg:%d bb:%d \n", i, (int)r, (int)g, (int)b, j, (int)rr, (int)gg, (int)bb);

            image[i] = (unsigned char)((float)rr*(float)255/(float)25);
            image[i+1] = (unsigned char)((float)gg*(float)255/(float)25);
            image[i+2] = (unsigned char)((float)bb*(float)255/(float)25);
            //printf("threadIdx.x: %d, blockIdx.x: %d, blockDim.x: %d i: %d\n", threadIdx.x, blockIdx.x, blockDim.x, i);
        }
    }
}

void deviceRun  (unsigned char* input,              // [in] array of inputs of RGB triplets
                 int width,
				 int rowSize,                        // [in] 1 row of image size
				 int height,
				 float *input_layer_weights, 
                 float *hidden_layer_neurons,
                 float *output_layer_weights,
                 unsigned char* output)
{
	int min = 1, max = 100;
	srand((unsigned int)time(NULL));
    int ranged_num = (rand() % (max - min + 1)) + min;

	for(int y=0; y<height; y++) {
		for (int x=0; x<width; x++) {
			int i = y * rowSize + x * NUM_PIXELS;
			forwardPropagation(input,
							input_layer_weights,
							hidden_layer_neurons,
							output_layer_weights,
							output,
							i);
			// if(i%100<ranged_num){
			// 	printf("input r:%.0f g:%.0f g:%.0f \n", (float)input[i], (float)input[i+1],(float)input[i+2]);
			// 	printf("output r:%.0f g:%.0f g:%.0f \n", (float)output[i], (float)output[i+1],(float)output[i+2]);
			// }
			ranged_num = (rand() % (max - min + 1)) + min;
		}
	}
}

void deviceTrain(unsigned char* input,              // [in] array of inputs of RGB triplets
                 float *input_layer_weights, 
                 float *hidden_layer_neurons,
                 float *output_layer_weights,
                 unsigned char* expected)    // [in] array of output of RGB triplets (for now)
{
	/*
	 * TODO random selection of training points
	 */
	unsigned char *output = (unsigned char*)malloc(TOTAL_DATA_BYTE_COUNT);
	float *input_errors = (float*)malloc(NUM_NEURONS*NUM_PIXELS*sizeof(float));
	float *output_errors = (float*)malloc(NUM_NEURONS*NUM_PIXELS*sizeof(float));

	srand((unsigned int)time(NULL));
	int i = 0;
	int min = 1, max = 100;
    int ranged_num = (rand() % (max - min + 1)) + min;

	for(i=0; i<NUM_TRAIN_DATA_POINTS; i++) {

		int index = rand() % NUM_TRAIN_DATA_POINTS * NUM_PIXELS;
		//printf("i %i \n");
		//printf("forwardPropagation \n");
		forwardPropagation(input,
							input_layer_weights,
							hidden_layer_neurons,
							output_layer_weights,
							output,
							index);
	
		//printf("findErrors \n");
		findErrors(input_layer_weights,
					hidden_layer_neurons,
					output_layer_weights,
					output,
					expected,
					index,
					input_errors,
					output_errors);

		//printf("backPropagation \n");
		backPropagation(input,
					input_layer_weights,
					hidden_layer_neurons,
					output_layer_weights,
					input_errors,
					output_errors);
		
		// if(i%100>ranged_num){
		// 	double r = absol((double)output[index] - (double)expected[index]) / 255.0;			
		// 	double g = absol((double)output[index+1] - (double)expected[index+1]) / 255.0;			
		// 	double b = absol((double)output[index+2] - (double)expected[index+2]) / 255.0;			
		// 	printf("Error index: %d r: %.2f %% g: %.2f %% b: %.2f %% mean: %.2f %%\n", i, r*100.0, g*100.0, b*100.0, (r+g+b)/3.0*100.0);
		// 	printf("r out: %f expected: %f input: %f\n", (float)output[index], (float)expected[index], (float)input[index]);
		// 	printf("g out: %f expected: %f input: %f\n", (float)output[index+1], (float)expected[index+1], (float)input[index+1]);
		// 	printf("b out: %f expected: %f input: %f\n", (float)output[index+2], (float)expected[index+2], (float)input[index+2]);
		// }
		ranged_num = (rand() % (max - min + 1)) + min;
	}

	free(output);
	free(input_errors);
	free(output_errors);
}

void forwardPropagation(unsigned char *input,
                        float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
						int index) 
{
	// normalize range (0-1)
	int i, j;
	double sum;
	int weightIndex;
	float out;

// --- input -> hidden layer ---------------

	for (j = 0; j < NUM_NEURONS; j ++)								// walk through all the destination neurons
	{
		sum = 0;
		weightIndex = j * NUM_PIXELS;
		for (i = 0; i < NUM_PIXELS; i ++)
		{
			// Matrix multiplication
			sum += (double)input[index+i] / 255.0 * input_weights[weightIndex + i];
		}
		//printf("j: %d sum: %f \n", j, sum);

		if (FUNC == 0) {
			hiddenLayer[j] = Lin_func(sum);							// linear filtering
		}
		else {
			hiddenLayer[j] = Sig_func(sum);							// sigmoid filtering
		}
		//printf("hiddenLayer[%d]: %f \n", j, hiddenLayer[j]);
	}

// --- hidden -> output --------------------

	for (i = 0; i < NUM_PIXELS; i ++)								// walk through destination RGB nodes
	{
		sum = 0;
		weightIndex = i * NUM_NEURONS;

		for (j = 0; j < NUM_NEURONS; j ++)							// walk through hidden layer
		{
			// matrix multiplication
			sum += hiddenLayer[j] * output_weights[weightIndex + j];
		}

		if (FUNC == 0) {
			out = Lin_func(sum);									// linear filtering
		}

		else {
			out = Sig_func(sum);									// sigmoid filtering
		}

		// scale range from (0-10) to (0-255)
		output[index+i] = quantize(out * 255.0);
		// printf("input[%d]: %f ", i, input[i]);
		// printf("output[%d]: %f ", i, output[i]);
		// printf("out: %f sum: %f ", out, sum);
	}
	// printf("\n");
}

void findErrors(float *input_weights,
				float *hiddenLayer,
				float *output_weights,
				unsigned char *output,
				unsigned char *expected,
				int index,
				float *input_errors,
				float *output_errors)
{
// --- error of output ---------------------
	int i;
	double totalError = 0;
	for (i = 0; i < NUM_PIXELS; i ++){
		// normalize to range (0 - 1)
		int p = index + i; 
		float out = (float)output[p]/255.0;
		float exp = (float)expected[p]/255.0;

		output_errors[i] = (exp - out) / NUM_PIXELS;
		//printf("output_errors[%d]: %f ", i, output_errors[i]);
		totalError += output_errors[i];
	}
	//printf("\n");

// --- error of hidden layer ---------------

	for ( i = 0; i < NUM_NEURONS; i ++)
	{
		float buff = 0;
		for (int j = 0; j <NUM_PIXELS; j ++){
			buff += input_weights[(i * NUM_PIXELS) + j] * output_errors[j];
		}

		input_errors[i] = hiddenLayer[i] * (1.0 - hiddenLayer[i] ) * buff;
		//printf("input_errors[%d]: %f ", i, input_errors[i]);
	}
	//printf("\n");
}

void backPropagation(unsigned char *input,
					float *input_weights,
					float *hiddenLayer,
					float *output_weights,
					float *input_errors,
					float *output_errors)
{
// --- wts change at output layer ----------

	int		i,j;
	int weightIndex;
	
	//printf("output layer \n");
	for (j = 0; j < NUM_PIXELS; j ++) {
		weightIndex = j * NUM_NEURONS;
		for (i = 0; i < NUM_NEURONS; i ++) {
			output_weights[weightIndex + i] += hiddenLayer[i] * output_errors[j] * LEARNING_RATE;		// dm[i][j] += y[i] * E4[j] * rt;
		}
	}
	
// --- wt change at hidden layer -----------
	//printf("hidden layer \n");
	for (i = 0; i < NUM_NEURONS; i ++){
		weightIndex = i * NUM_PIXELS;
		for (j = 0; j < NUM_PIXELS; j ++) {
			float in = (float)input[j]/255.0;
			input_weights[weightIndex+j] += in * input_errors[i] * LEARNING_RATE;			// dm2[i][j] += x[i] * E3[j] * rt;
		}
	}
}

unsigned char quantize(float value) {
	if (value > 255)
		return 255;
	else if (value < 0)
		return 0;
	else
		return (unsigned char)value;
}

float absol(double value)
{
	if (value >= 0)												// when (+) or zero
		return value;

	else															
		return (0.0 - value);									// return (+) when (-) 
}

float Lin_func(double out)
{
	if (out > 1)												// upper bound. clip
		return 1;

	else if (out < 0)											// lower bound. clip
		return 0;
	
	else
		return out;												// linear function
}

float Sig_func(double out)
{
	double e = 2.718281828; 									// natural log value
	double result = 1.0 / (1.0 + pow(e, -out));				// sigmoid function
	//printf("out: %f result: %f ", out, result);
	return (float)result;
}
