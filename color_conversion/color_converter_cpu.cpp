#include "color_converter_cpu.h"
#include "icc_parser.hpp"
#include "support.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>


float labFunctionCPU(float value)
{
    if (value > 0.0088564517f)
        return cbrtf(value);

    return (903.296296f * value + 16.0f) / 116.0f;
}
// Interpolates values in the A and B curve LUTs
float interpolateCurveCPU(
    float value,
    const float *lut,
    int lut_size
)
{
    // Clamp value to [0, 1]
    value = fminf(fmaxf(value, 0.0f), 1.0f);

    float index = value * (lut_size - 1);

    int low = (int)index;
    int high = (low < lut_size - 1) ? low + 1 : low;

    float fraction = index - low;

    return lut[low] + fraction * (lut[high] - lut[low]);
}

void interpolateCMYKCLUTCPU(
    float l,
    float a,
    float b,
    const float *cmyk_lut,
    float *cmyk
)
{
    // Scale normalized input to CLUT coordinates
    l = fminf(fmaxf(l, 0.0f), 1.0f) * (CLUT_GRID_SIZE - 1);
    a = fminf(fmaxf(a, 0.0f), 1.0f) * (CLUT_GRID_SIZE - 1);
    b = fminf(fmaxf(b, 0.0f), 1.0f) * (CLUT_GRID_SIZE - 1);

    int l_low = (int)l;
    int a_low = (int)a;
    int b_low = (int)b;

    // Prevent accessing outside the CLUT
    if (l_low == CLUT_GRID_SIZE - 1)
        l_low--;

    if (a_low == CLUT_GRID_SIZE - 1)
        a_low--;

    if (b_low == CLUT_GRID_SIZE - 1)
        b_low--;

    // Fractional distances
    float l_fraction = l - l_low;
    float a_fraction = a - a_low;
    float b_fraction = b - b_low;

    // Initialize output channels
    for (int c = 0; c < CLUT_CHANNELS; c++)
        cmyk[c] = 0.0f;

    // Interpolate between the eight surrounding nodes
    for (int i = 0; i < 2; i++)
    {
        for (int j = 0; j < 2; j++)
        {
            for (int k = 0; k < 2; k++)
            {
                float weight =
                    (i ? l_fraction : 1.0f - l_fraction) *
                    (j ? a_fraction : 1.0f - a_fraction) *
                    (k ? b_fraction : 1.0f - b_fraction);

                int index =
                    (((l_low + i) * CLUT_GRID_SIZE
                    + (a_low + j)) * CLUT_GRID_SIZE
                    + (b_low + k)) * CLUT_CHANNELS;

                for (int c = 0; c < CLUT_CHANNELS; c++)
                {
                    cmyk[c] += weight * cmyk_lut[index + c];
                }
            }
        }
    }
}

// Converts and RGB image to CMYK
void convertRGBToCMYKCPU(
    uint8_t *input_image,
    uint8_t *output_image,
    uint32_t image_width,
    int32_t  image_height,
    uint32_t row_size,
    float   *XYZ_matrix,
    float   *red_TRC_lut,
    float   *green_TRC_lut,
    float   *blue_TRC_lut,
    float   *l_b_curve,
    float   *a_b_curve,
    float   *b_b_curve,
    float   *cmyk_lut,
    float   *cyan_a_curve,
    float   *magenta_a_curve,
    float   *yellow_a_curve,
    float   *black_a_curve,
    float    lab_scale
)
{
    uint32_t actual_height = abs(image_height);

    for (uint32_t j = 0; j < actual_height; j++) {
        for (uint32_t i = 0; i < image_width; i++) {
            uint32_t idx = i;
            uint32_t idy = j;

            // Locate input pixel (BGR format)
            size_t input_idx = (size_t)idy * row_size + idx * 3;

            uint8_t b = input_image[input_idx];
            uint8_t g = input_image[input_idx + 1];
            uint8_t r = input_image[input_idx + 2];

            // Apply source tone response curves
            float linear_r = red_TRC_lut[r];
            float linear_g = green_TRC_lut[g];
            float linear_b = blue_TRC_lut[b];

            // RGB to XYZ matrix multiplication
            float X = XYZ_matrix[0] * linear_r
                    + XYZ_matrix[1] * linear_g
                    + XYZ_matrix[2] * linear_b;

            float Y = XYZ_matrix[3] * linear_r
                    + XYZ_matrix[4] * linear_g
                    + XYZ_matrix[5] * linear_b;

            float Z = XYZ_matrix[6] * linear_r
                    + XYZ_matrix[7] * linear_g
                    + XYZ_matrix[8] * linear_b;

            // XYZ to CIELAB using the ICC D50 reference white
            float fx = labFunctionCPU(X / 0.9642f);
            float fy = labFunctionCPU(Y);
            float fz = labFunctionCPU(Z / 0.8249f);

            float L = 116.0f * fy - 16.0f;
            float A = 500.0f * (fx - fy);
            float B = 200.0f * (fy - fz);

            // Normalize CIELAB to [0, 1]
            L = fminf(fmaxf(L / 100.0f, 0.0f), 1.0f);
            A = fminf(fmaxf((A + 128.0f) / 255.0f, 0.0f), 1.0f);
            B = fminf(fmaxf((B + 128.0f) / 255.0f, 0.0f), 1.0f);

            // Apply B curves
            L = interpolateCurveCPU(L * lab_scale, l_b_curve, B_CURVE_SIZE);
            A = interpolateCurveCPU(A * lab_scale, a_b_curve, B_CURVE_SIZE);
            B = interpolateCurveCPU(B * lab_scale, b_b_curve, B_CURVE_SIZE);

            // Apply CMYK CLUT
            float cmyk[4];

            interpolateCMYKCLUTCPU(L, A, B, cmyk_lut, cmyk);

            // Apply A curves
            cmyk[0] = interpolateCurveCPU(cmyk[0], cyan_a_curve, A_CURVE_SIZE);
            cmyk[1] = interpolateCurveCPU(cmyk[1], magenta_a_curve, A_CURVE_SIZE);
            cmyk[2] = interpolateCurveCPU(cmyk[2], yellow_a_curve, A_CURVE_SIZE);
            cmyk[3] = interpolateCurveCPU(cmyk[3], black_a_curve, A_CURVE_SIZE);

            // Locate output pixel (CMYK format, no padding)
            size_t output_idx = ((size_t)idy * image_width + idx) * 4;

            // Convert normalized CMYK to 8-bit CMYK
            for (int c = 0; c < 4; c++)
            {
                float value = fminf(fmaxf(cmyk[c], 0.0f), 1.0f);

                output_image[output_idx + c] =
                    (uint8_t)nearbyintf(value * 255.0f);
            }
        }
    }
}

uint8_t inverseTRCCPU(float linear, const float *inverse_lut)
{
    // Clamp linear RGB to [0, 1]
    linear = fminf(fmaxf(linear, 0.0f), 1.0f);

    float index = linear * (INVERSE_TRC_SIZE - 1);
    int low = (int)index;
    int high = (low < INVERSE_TRC_SIZE - 1) ? low + 1 : low;
    float fraction = index - low;

    // Interpolate and convert normalized RGB to 8-bit RGB
    float value = inverse_lut[low]
                + fraction * (inverse_lut[high] - inverse_lut[low]);

    return (uint8_t)nearbyintf(value * 255.0f);
}

void convertRGBToRGBCPU(
    const uint8_t *input_image,
    uint8_t *output_image,
    uint32_t image_width,
    int32_t  image_height,
    uint32_t row_size,
    const float *XYZ_matrix,
    const float *inverse_XYZ_matrix,
    const float *red_TRC_lut,
    const float *green_TRC_lut,
    const float *blue_TRC_lut,
    const float *red_inverse_TRC_lut,
    const float *green_inverse_TRC_lut,
    const float *blue_inverse_TRC_lut
)
{
    uint32_t actual_height = abs(image_height);

    for (uint32_t idx = 0; idx < image_width; idx++) {
        for (uint32_t idy = 0; idy < actual_height; idy++) {

            // Locate input pixel (BGR format)
            size_t pixel_idx = (size_t)idy * row_size + idx * 3;

            uint8_t b = input_image[pixel_idx];
            uint8_t g = input_image[pixel_idx + 1];
            uint8_t r = input_image[pixel_idx + 2];

            // Apply source tone response curves
            float linear_r = red_TRC_lut[r];
            float linear_g = green_TRC_lut[g];
            float linear_b = blue_TRC_lut[b];

            // RGB to XYZ matrix multiplication
            float X = XYZ_matrix[0] * linear_r
                    + XYZ_matrix[1] * linear_g
                    + XYZ_matrix[2] * linear_b;

            float Y = XYZ_matrix[3] * linear_r
                    + XYZ_matrix[4] * linear_g
                    + XYZ_matrix[5] * linear_b;

            float Z = XYZ_matrix[6] * linear_r
                    + XYZ_matrix[7] * linear_g
                    + XYZ_matrix[8] * linear_b;

            // XYZ to destination linear RGB
            linear_r = inverse_XYZ_matrix[0] * X
                    + inverse_XYZ_matrix[1] * Y
                    + inverse_XYZ_matrix[2] * Z;

            linear_g = inverse_XYZ_matrix[3] * X
                    + inverse_XYZ_matrix[4] * Y
                    + inverse_XYZ_matrix[5] * Z;

            linear_b = inverse_XYZ_matrix[6] * X
                    + inverse_XYZ_matrix[7] * Y
                    + inverse_XYZ_matrix[8] * Z;

            // Apply destination inverse tone response curves
            r = inverseTRCCPU(linear_r, red_inverse_TRC_lut);
            g = inverseTRCCPU(linear_g, green_inverse_TRC_lut);
            b = inverseTRCCPU(linear_b, blue_inverse_TRC_lut);

            // Store output (BGR format with BMP row padding)
            output_image[pixel_idx]     = b;
            output_image[pixel_idx + 1] = g;
            output_image[pixel_idx + 2] = r;
            }
    }
}