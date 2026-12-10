#ifndef COLOR_CONVERTER_CPU_H
#define COLOR_CONVERTER_CPU_H

#include <stdint.h>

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
);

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
);

#endif
