#include "color_converter.cuh"
#include "icc_parser.hpp"
#include "support.h"
#include <stdio.h>
#include <stdlib.h>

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

    for (int i = 0; i < image_width; i++) {
        for (int j = 0; j < actual_height; j++) {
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
            float fx = labFunction(X / 0.9642f);
            float fy = labFunction(Y);
            float fz = labFunction(Z / 0.8249f);

            float L = 116.0f * fy - 16.0f;
            float A = 500.0f * (fx - fy);
            float B = 200.0f * (fy - fz);

            // Normalize CIELAB to [0, 1]
            L = fminf(fmaxf(L / 100.0f, 0.0f), 1.0f);
            A = fminf(fmaxf((A + 128.0f) / 255.0f, 0.0f), 1.0f);
            B = fminf(fmaxf((B + 128.0f) / 255.0f, 0.0f), 1.0f);

            // Apply B curves
            L = interpolateCurve(L * lab_scale, l_b_curve, B_CURVE_SIZE);
            A = interpolateCurve(A * lab_scale, a_b_curve, B_CURVE_SIZE);
            B = interpolateCurve(B * lab_scale, b_b_curve, B_CURVE_SIZE);

            // Apply CMYK CLUT
            float cmyk[4];

            interpolateCMYKCLUT(L, A, B, cmyk_lut, cmyk);

            // Apply A curves
            cmyk[0] = interpolateCurve(cmyk[0], cyan_a_curve, A_CURVE_SIZE);
            cmyk[1] = interpolateCurve(cmyk[1], magenta_a_curve, A_CURVE_SIZE);
            cmyk[2] = interpolateCurve(cmyk[2], yellow_a_curve, A_CURVE_SIZE);
            cmyk[3] = interpolateCurve(cmyk[3], black_a_curve, A_CURVE_SIZE);

            // Locate output pixel (CMYK format, no padding)
            size_t output_idx = ((size_t)idy * image_width + idx) * 4;

            // Convert normalized CMYK to 8-bit CMYK
            for (int c = 0; c < 4; c++)
            {
                float value = fminf(fmaxf(cmyk[c], 0.0f), 1.0f);

                output_image[output_idx + c] =
                    (uint8_t)__float2int_rn(value * 255.0f);
            }
        }
    }
}

