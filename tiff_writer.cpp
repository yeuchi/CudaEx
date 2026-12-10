#include "tiff_writer.h"
#include <stdlib.h>

void writeTag(FILE* f, uint16_t tag, uint16_t field_type, uint32_t val_count, uint32_t value) {
    fwrite(&tag, 2, 1, f);
    fwrite(&field_type, 2, 1, f);
    fwrite(&val_count, 4, 1, f);
    fwrite(&value, 4, 1, f);
}

void writeTagLarge(FILE* f, uint16_t tag, uint16_t field_type, uint32_t val_count, uint32_t val_offset, char* value) {
    writeTag(f, tag, field_type, val_count, val_offset);
    long saved_pos = ftell(f);
    fseek(f, val_offset, SEEK_SET);
    int size = 0;
    switch (field_type) {
        case 1: size = 1; break; //byte
        case 2: size = 1; break; //ASCII
        case 3: size = 2; break; //short
        case 4: size = 4; break; //long
        case 5: size = 8; break; //rational (long/long)
    }
    fwrite(value, size, val_count, f);
    fseek(f, saved_pos, SEEK_SET);
}
//Image_len (length of one row in pixels)
//Image Width (height of one column or row count in pixels)
//image data is "chunked", each pixel's 4 bytes, stored in CYMK order, are stored together. not as seperate planes.
void writeCYMK(char* file_name, char* image_data, short img_len, short img_width) {
    //Write header (big endian)
    FILE *tif;
    tif = fopen(file_name, "wb");
    if (tif == NULL) {return;}
    //Write header
    char header[] = {'I', 'I', 42, 0, 8, 0, 0, 0};
    fwrite(header, sizeof(char), 8, tif);
    //Write tag count
    uint16_t tag_count = 14;
    fwrite(&tag_count, 1, 2, tif);
    
    int rowsPerStrip = 8000/(img_len*4);
    if (rowsPerStrip < 1) {rowsPerStrip = 1;}
    if (rowsPerStrip > img_width) {rowsPerStrip = img_width;}
    int stripByteCount = rowsPerStrip * img_len * 4;
    int stripCount = (img_width + (rowsPerStrip-1)) / rowsPerStrip;
    uint32_t xtraDataStart = 8 + 2 + tag_count*12 + 4; //starts after all the tags

    writeTag(tif, 256, 3, 1, img_len); //(I know these look swapped trust me they're right)
    writeTag(tif, 257, 3, 1, img_width);
    
    uint16_t eights[] = {8, 8, 8, 8};
    writeTagLarge(tif, 258, 3, 4, xtraDataStart, (char*)eights); //bit depth 8 for all four channels
    xtraDataStart += 8;
    writeTag(tif, 259, 3, 1, 1); //No compression
    writeTag(tif, 262, 3, 1, 5); //CYMK image
    
    uint32_t* stripPositions = (uint32_t*) malloc(4 * stripCount);
    for (int i=0; i<stripCount; i++) {
        uint32_t img_start = xtraDataStart + 
            (stripCount > 1 ? 8 * stripCount : 0) + 16;

        stripPositions[i] = img_start + (uint32_t)stripByteCount*i;
    }

    if (stripCount == 1) {
        writeTag(tif, 273, 4, 1, stripPositions[0]);
    }
    else {
        writeTagLarge(tif, 273, 4, stripCount, xtraDataStart, (char*)stripPositions); //strip offsets
        xtraDataStart += 4 * stripCount;
    }

    writeTag(tif, 277, 3, 1, 4); //four colors per pixel
    writeTag(tif, 278, 3, 1, rowsPerStrip);

    uint32_t* stripSizes = (uint32_t*) malloc(4 * stripCount);
    for (int i=0; i<stripCount; i++) {
        stripSizes[i] = (i == stripCount-1)
            ? (img_width - rowsPerStrip*i) * (uint32_t)img_len * 4
            : stripByteCount;
    }

    if (stripCount == 1) {
        writeTag(tif, 279, 4, 1, stripSizes[0]);
    }
    else {
        writeTagLarge(tif, 279, 4, stripCount, xtraDataStart, (char*)stripSizes); //byte count for each strip
        xtraDataStart += 4 * stripCount;
}


    uint32_t XRes[] = {(uint32_t)img_len, 400};
    uint32_t YRes[] = {(uint32_t)img_width, 400};
    writeTagLarge(tif, 282, 5, 1, xtraDataStart, (char*)XRes);
    xtraDataStart += 8;
    writeTagLarge(tif, 283, 5, 1, xtraDataStart, (char*)YRes);
    xtraDataStart += 8;

    writeTag(tif, 284, 3, 1, 1); //image data stored plane by plane
    writeTag(tif, 296, 3, 1, 1); //no relation to physical size
    writeTag(tif, 332, 3, 1, 1); //fourth color specification (unspecified (no CYMK specification))
    char zeroes[] = {0, 0, 0, 0};
    fwrite(zeroes, 1, 4, tif); //Position of next IFD (NULL)

    fseek(tif, xtraDataStart, SEEK_SET);
    size_t row_size = (size_t)img_len * 4;
    // Write in reverse because .bmp is bottom up ordering, but .tiff is top to bottom ordering
    for(int i = img_width - 1; i >= 0; i--) {
        fwrite(image_data + i * row_size, 1, row_size, tif);
    }

    fclose(tif);
    free(stripPositions);
    free(stripSizes);
    //Tags are 12 byte packets of information
    /* Needed tags for a CYMK image:
     * ImageWidth 256
     * ImageLength 257
     * BitsPerSample 258 (different)
     * Compression 259
     * PhotometricInterpretation 262
     * StripOffsets 273
     * SamplesPerPixel 277 (different)
     * RowsPerStrip 278
     * StripByteCounts 279
     * XResolution 282
     * YResolution 283
     * PlanarConfiguration 284
     * ResolutionUnit 296
     * ExtraSamples 338 (extra)
     */

}