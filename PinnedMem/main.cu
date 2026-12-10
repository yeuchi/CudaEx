#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <glob.h>
#include <string.h>
#include <cuda_runtime.h>
#include "support.h"
#include "color_converter.cuh"
#include "icc_parser.hpp"
#include "../tiff_writer.h"
#include "../color_conversion/color_converter_cpu.h"

double benchmark_kernel_seconds = 0.0;

// Compare actual pixel channels, excluding BMP row padding.
struct ComparisonResult
{
    size_t different_channels;
    size_t channels_over_tolerance;
    int max_error;
};

ComparisonResult compareImages(
    const unsigned char *golden_image,
    const unsigned char *output_image,
    size_t row_bytes,
    size_t row_stride,
    int height
)
{
    ComparisonResult result = {};

    for(int j = 0; j < height; j++)
    {
        size_t offset = (size_t)j * row_stride;
        for(size_t i = 0; i < row_bytes; i++)
        {
            int error = abs((int)golden_image[offset + i] -
                            (int)output_image[offset + i]);

            if(error != 0)
                result.different_channels++;
            if(error > 1)
                result.channels_over_tolerance++;
            if(error > result.max_error)
                result.max_error = error;
        }
    }

    return result;
}

// Store all ICC profile data in a single pinned allocation
struct ProfileData
{
    float h_XYZ_matrix[9];
    float h_red_TRC_lut[256];
    float h_green_TRC_lut[256];
    float h_blue_TRC_lut[256];

    float h_inverse_XYZ_matrix[9];
    float h_red_inverse_TRC_lut[INVERSE_TRC_SIZE];
    float h_green_inverse_TRC_lut[INVERSE_TRC_SIZE];
    float h_blue_inverse_TRC_lut[INVERSE_TRC_SIZE];
};

// Store destination CMYK data in a separate pinned allocation
struct CMYKProfileData
{
    float h_l_b_curve[B_CURVE_SIZE];
    float h_a_b_curve[B_CURVE_SIZE];
    float h_b_b_curve[B_CURVE_SIZE];
    float h_cmyk_lut[CLUT_NODE_COUNT * CLUT_CHANNELS];
    float h_cyan_a_curve[A_CURVE_SIZE];
    float h_magenta_a_curve[A_CURVE_SIZE];
    float h_yellow_a_curve[A_CURVE_SIZE];
    float h_black_a_curve[A_CURVE_SIZE];
};

int processImage(int argc, char *argv[])
{
    Timer timer;
    Timer total_timer;
    Timer validation_timer;
    cudaError_t cuda_ret;

    double host_seconds = 0.0;
    double conversion_seconds = 0.0;
    double output_seconds = 0.0;
    double cpu_seconds = 0.0;
    double validation_seconds = 0.0;
    ComparisonResult comparison = {};
    benchmark_kernel_seconds = 0.0;

    // Initialize host variables ----------------------------------------------
    startTime(&total_timer);
    printf("\nSetting up the problem..."); fflush(stdout);
    startTime(&timer);

    // Read input image information
    int width = 0, height = 0, rowSize = 0;
    unsigned char *image;

    readBmpInfo(&width, &height, &rowSize, argv[1]);

    if(width <= 0 || height == 0 || height == INT_MIN ||
       rowSize <= 0 || (size_t)rowSize < (size_t)width * 3)
    {
        fprintf(stderr, "Invalid BMP dimensions or row size\n");
        return 1;
    }

    size_t image_size = (size_t)abs(height) * rowSize;

    // The existing readBmp interface uses an integer image size
    if(image_size > INT_MAX)
    {
        fprintf(stderr, "Image too large for readBmp\n");
        return 1;
    }

    // Allocate pinned host image
    cuda_ret = cudaMallocHost((void**)&image, image_size);
    if(cuda_ret != cudaSuccess)
    {
        fprintf(stderr, "Pinned allocation failed image: %s\n",
                cudaGetErrorString(cuda_ret));
        return 1;
    }

    readBmp(image, (int)image_size, argv[1]);

    // Allocate pinned host matrices and TRC LUTs
    ProfileData *profile;

    cuda_ret = cudaMallocHost((void**)&profile, sizeof(ProfileData));
    if(cuda_ret != cudaSuccess)
    {
        fprintf(stderr, "Pinned allocation failed profile: %s\n",
                cudaGetErrorString(cuda_ret));
        cudaFreeHost(image);
        return 1;
    }

    // Read source RGB profile
    if(!readSRGBProfile(
        argv[2],
        profile->h_XYZ_matrix,
        profile->h_red_TRC_lut,
        profile->h_green_TRC_lut,
        profile->h_blue_TRC_lut
    ))
    {
        cudaFreeHost(profile);
        cudaFreeHost(image);
        return 1;
    }

    // Determine destination color space
    cmsHPROFILE destination_profile = cmsOpenProfileFromFile(argv[3], "r");

    if(destination_profile == NULL)
    {
        fprintf(stderr, "Unable to open destination ICC profile\n");
        cudaFreeHost(profile);
        cudaFreeHost(image);
        return 1;
    }

    cmsColorSpaceSignature destination_space = cmsGetColorSpace(destination_profile);
    cmsCloseProfile(destination_profile);

    if(destination_space != cmsSigRgbData && destination_space != cmsSigCmykData)
    {
        fprintf(stderr, "Destination ICC profile must be RGB or CMYK\n");
        cudaFreeHost(profile);
        cudaFreeHost(image);
        return 1;
    }

    unsigned char *output_image = image;

    // RGB to RGB conversion --------------------------------------------------
    if(destination_space == cmsSigRgbData)
    {
        // Read destination RGB profile
        if(!readRGBOutputProfile(
            argv[3],
            profile->h_inverse_XYZ_matrix,
            profile->h_red_inverse_TRC_lut,
            profile->h_green_inverse_TRC_lut,
            profile->h_blue_inverse_TRC_lut
        ))
        {
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        stopTime(&timer);
        host_seconds = elapsedTime(timer);
        printf("Host setup: %f s\n", host_seconds);
        printf("Image dimensions: %d x %d\n", width, abs(height));
        printf("Pixel Count: %zu\n", (size_t)width * abs(height));

        // Generate CPU golden output before the in-place GPU conversion.
        startTime(&validation_timer);
        unsigned char *golden_image = (unsigned char*)malloc(image_size);

        if(golden_image == NULL)
        {
            fprintf(stderr, "Unable to allocate RGB golden image\n");
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        startTime(&timer);
        convertRGBToRGBCPU(
            image,
            golden_image,
            width,
            height,
            rowSize,
            profile->h_XYZ_matrix,
            profile->h_inverse_XYZ_matrix,
            profile->h_red_TRC_lut,
            profile->h_green_TRC_lut,
            profile->h_blue_TRC_lut,
            profile->h_red_inverse_TRC_lut,
            profile->h_green_inverse_TRC_lut,
            profile->h_blue_inverse_TRC_lut
        );
        stopTime(&timer);
        cpu_seconds = elapsedTime(timer);
        stopTime(&validation_timer);
        validation_seconds += elapsedTime(validation_timer);

        // Perform GPU color conversion -------------------------------------------
        printf("Launching RGB to RGB conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToRGB(
            image,
            output_image,
            width,
            height,
            rowSize,
            profile->h_XYZ_matrix,
            profile->h_inverse_XYZ_matrix,
            profile->h_red_TRC_lut,
            profile->h_green_TRC_lut,
            profile->h_blue_TRC_lut,
            profile->h_red_inverse_TRC_lut,
            profile->h_green_inverse_TRC_lut,
            profile->h_blue_inverse_TRC_lut
        );

        stopTime(&timer);
        conversion_seconds = elapsedTime(timer);
        printf("Total GPU conversion: %f s\n", conversion_seconds);

        // Compare BGR pixel bytes, excluding BMP padding.
        startTime(&validation_timer);
        comparison = compareImages(golden_image, output_image,
                                   (size_t)width * 3, rowSize, abs(height));
        free(golden_image);
        stopTime(&validation_timer);
        validation_seconds += elapsedTime(validation_timer);
    }

    // RGB to CMYK conversion -------------------------------------------------
    else
    {
        // The TIFF writer accepts positive short dimensions
        if(width > SHRT_MAX || abs(height) > SHRT_MAX)
        {
            fprintf(stderr, "CMYK image dimensions exceed TIFF writer limits\n");
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        // Allocate pinned destination CMYK profile data
        CMYKProfileData *cmyk_profile;

        cuda_ret = cudaMallocHost((void**)&cmyk_profile, sizeof(CMYKProfileData));
        if(cuda_ret != cudaSuccess)
        {
            fprintf(stderr, "Pinned allocation failed CMYK profile: %s\n",
                    cudaGetErrorString(cuda_ret));
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        if(!readCMYKOutputProfile(
            argv[3],
            cmyk_profile->h_l_b_curve,
            cmyk_profile->h_a_b_curve,
            cmyk_profile->h_b_b_curve,
            cmyk_profile->h_cmyk_lut,
            cmyk_profile->h_cyan_a_curve,
            cmyk_profile->h_magenta_a_curve,
            cmyk_profile->h_yellow_a_curve,
            cmyk_profile->h_black_a_curve
        ))
        {
            cudaFreeHost(cmyk_profile);
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        // CMYK output contains four bytes per pixel, with no BMP padding
        if((size_t)width > SIZE_MAX / 4 / (size_t)abs(height))
        {
            fprintf(stderr, "CMYK image is too large\n");
            cudaFreeHost(cmyk_profile);
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        size_t output_size = (size_t)width * abs(height) * 4;

        // Allocate pinned host CMYK output image
        cuda_ret = cudaMallocHost((void**)&output_image, output_size);
        if(cuda_ret != cudaSuccess)
        {
            fprintf(stderr, "Pinned allocation failed CMYK output image: %s\n",
                    cudaGetErrorString(cuda_ret));
            cudaFreeHost(cmyk_profile);
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        stopTime(&timer);
        host_seconds = elapsedTime(timer);
        printf("Host setup: %f s\n", host_seconds);
        printf("Image dimensions: %d x %d\n", width, abs(height));
        printf("Pixel Count: %zu\n", (size_t)width * abs(height));

        // Use the same Lab scaling for CPU and GPU conversion.
        const float lab_scale = 1.0f;

        // Generate CPU golden output.
        startTime(&validation_timer);
        unsigned char *golden_image = (unsigned char*)malloc(output_size);

        if(golden_image == NULL)
        {
            fprintf(stderr, "Unable to allocate CMYK golden image\n");
            cudaFreeHost(output_image);
            cudaFreeHost(cmyk_profile);
            cudaFreeHost(profile);
            cudaFreeHost(image);
            return 1;
        }

        startTime(&timer);
        convertRGBToCMYKCPU(
            image,
            golden_image,
            width,
            height,
            rowSize,
            profile->h_XYZ_matrix,
            profile->h_red_TRC_lut,
            profile->h_green_TRC_lut,
            profile->h_blue_TRC_lut,
            cmyk_profile->h_l_b_curve,
            cmyk_profile->h_a_b_curve,
            cmyk_profile->h_b_b_curve,
            cmyk_profile->h_cmyk_lut,
            cmyk_profile->h_cyan_a_curve,
            cmyk_profile->h_magenta_a_curve,
            cmyk_profile->h_yellow_a_curve,
            cmyk_profile->h_black_a_curve,
            lab_scale
        );
        stopTime(&timer);
        cpu_seconds = elapsedTime(timer);
        stopTime(&validation_timer);
        validation_seconds += elapsedTime(validation_timer);

        // Perform GPU color conversion ---------------------------------------
        printf("Launching RGB to CMYK conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToCMYK(
            image,
            output_image,
            width,
            height,
            rowSize,
            profile->h_XYZ_matrix,
            profile->h_red_TRC_lut,
            profile->h_green_TRC_lut,
            profile->h_blue_TRC_lut,
            cmyk_profile->h_l_b_curve,
            cmyk_profile->h_a_b_curve,
            cmyk_profile->h_b_b_curve,
            cmyk_profile->h_cmyk_lut,
            cmyk_profile->h_cyan_a_curve,
            cmyk_profile->h_magenta_a_curve,
            cmyk_profile->h_yellow_a_curve,
            cmyk_profile->h_black_a_curve,
            lab_scale
        );

        stopTime(&timer);
        conversion_seconds = elapsedTime(timer);
        printf("Total GPU conversion: %f s\n", conversion_seconds);

        // Compare all four CMYK channels (no row padding).
        startTime(&validation_timer);
        comparison = compareImages(golden_image, output_image,
                                   (size_t)width * 4, (size_t)width * 4, abs(height));
        free(golden_image);
        stopTime(&validation_timer);
        validation_seconds += elapsedTime(validation_timer);

        cudaFreeHost(cmyk_profile);
    }

    // Write output image -----------------------------------------------------
    if(destination_space == cmsSigRgbData)
    {
        printf("Writing output image..."); fflush(stdout);
        startTime(&timer);

        char output_file[] = "../output_images/pinned_rgb_processed.bmp";
        writeBmp(output_file, output_image, width, height, rowSize);

        stopTime(&timer);
        output_seconds = elapsedTime(timer);
        printf("Output writing: %f s\n", output_seconds);
    }
    else
    {
        printf("Writing output image..."); fflush(stdout);
        startTime(&timer);

        char output_file[] = "../output_images/pinned_cmyk_processed.tiff";
        writeCYMK(output_file, (char*)output_image, (short)width, (short)abs(height));

        stopTime(&timer);
        output_seconds = elapsedTime(timer);
        printf("Output writing: %f s\n", output_seconds);
    }

    // Free memory ------------------------------------------------------------
    if(output_image != image)
        cudaFreeHost(output_image);

    cudaFreeHost(profile);
    cudaFreeHost(image);

    stopTime(&total_timer);
    // Exclude CPU validation and output file writing.
    double total_seconds = elapsedTime(total_timer)
                         - validation_seconds
                         - output_seconds;

    printf("Total GPU execution excluding validation and writing: %.9f s\n",
           total_seconds);

    const char *validation_status = comparison.channels_over_tolerance == 0
        ? "PASS" : "FAIL";

    printf("CPU conversion: %.9f s\n", cpu_seconds);
    printf("Different channels: %zu\n", comparison.different_channels);
    printf("Channels differing by more than 1: %zu\n", comparison.channels_over_tolerance);
    printf("Maximum channel error: %d\n", comparison.max_error);
    printf("Validation: %s\n", validation_status);

    // Extract filename from path
    const char *filename = strrchr(argv[1], '/');
    filename = (filename == NULL) ? argv[1] : filename + 1;

    // Print tab-separated benchmark results
    printf("BENCH\t%s\t%d\t%d\t%zu\t%.9f\t%.9f\t%.9f\t%.9f\t%.9f\t%.9f\t%zu\t%zu\t%d\t%s\n",
           filename,
           width,
           abs(height),
           (size_t)width * abs(height),
           host_seconds,
           benchmark_kernel_seconds,
           conversion_seconds,
           output_seconds,
           total_seconds,
           cpu_seconds,
           comparison.different_channels,
           comparison.channels_over_tolerance,
           comparison.max_error,
           validation_status);

    return comparison.channels_over_tolerance == 0 ? 0 : 1;
}

int main (int argc, char *argv[])
{
    if(argc != 4)
    {
        printf("Usage: %s <input.bmp or --all> <source.icc> <destination.icc>\n",
               argv[0]);
        return 1;
    }

    /*
    Example Command Line
    This is just for copy paste ease

    ./pin ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/ClayRGB-elle-V4-g22.icc
    ./pin ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/APTEC_Offset_Coated_LinearCTV_2025.icc
    ./pin --all ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/ClayRGB-elle-V4-g22.icc
    ./pin --all ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/APTEC_Offset_Coated_LinearCTV_2025.icc
    For writing to file
    ./pin --all ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/ClayRGB-elle-V4-g22.icc | grep '^BENCH' | cut -f2- | tee pinned_rgb_results.tsv
    ./pin --all ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/APTEC_Offset_Coated_LinearCTV_2025.icc | grep '^BENCH' | cut -f2- | tee pinned_cmyk_results.tsv
    */

    // Initialize CUDA before starting any benchmark timers
    cudaError_t cuda_ret = cudaFree(0);
    if(cuda_ret != cudaSuccess)
    {
        fprintf(stderr, "Unable to initialize CUDA: %s\n",
                cudaGetErrorString(cuda_ret));
        return 1;
    }

    // Print benchmark column headers
    printf("BENCH\tImage\tWidth\tHeight\tPixel Count\tHost setup (s)\t"
           "Kernel execution (s)\tTotal conversion (s)\t"
           "Output writing (s)\tGPU path total excluding validation and writing (s)\t"
           "CPU conversion (s)\tDifferent channels\tChannels over tolerance\t"
           "Max channel error\tValidation\n");

    // Process a single image
    if(strcmp(argv[1], "--all") != 0)
    {
        return processImage(argc, argv);
    }

    // Find all BMP files
    glob_t files = {};

    if(glob("../input_images/*.[bB][mM][pP]", 0, NULL, &files) != 0)
    {
        fprintf(stderr, "Unable to find BMP files in ../input_images/\n");
        globfree(&files);
        return 1;
    }

    int status = 0;

    // Process each BMP file
    for(size_t i = 0; i < files.gl_pathc; i++)
    {
        char *image_args[] = {
            argv[0],
            files.gl_pathv[i],
            argv[2],
            argv[3],
            NULL
        };

        if(processImage(4, image_args) != 0)
        {
            fprintf(stderr, "Failed to process %s\n", files.gl_pathv[i]);
            status = 1;
        }
    }

    globfree(&files);

    return status;
}
