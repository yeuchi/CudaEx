#ifndef TIFF_WRITER_H
#define TIFF_WRITER_H

#include <stdio.h>
#include <stdint.h>

void writeTag(FILE* f, uint16_t tag, uint16_t field_type, uint32_t val_count, uint32_t value);
void writeTagLarge(FILE* f, uint16_t tag, uint16_t field_type, uint32_t val_count, uint32_t val_offset, char* value);
void writeCYMK(char* file_name, char* image_data, short img_len, short img_width);

#endif