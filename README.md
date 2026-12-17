# EE5351 Team Project - Color Mapping
Course: Applied Parallel Programming, University of Minnesota \
Instructor: Prof. John Sartori (jsartori@umn.edu) \
Teaching Assistant: Tonushree Dutta (dutta085@umn.edu) \
Team Members: Amber Deslauriers, Miles Olson (ols00122@umn.edu), Chi Yeung (yeun0007@umn.edu) \
Computer: GPU Lab - server 21 with GeForce 1080 and C++

## Build Instructions
1. Navigate to project directory (RGBInputs, UnifiedMem, DoubleBuf, PinnedMem)
2. Enter 'make' into console
3. Use console command examples in each main function or in sections in README

## Directory Structure
CudaEx
├───bpn
├───bpn_geromidg
│   └───src
├───bpn_thoenig
│   └───.vscode
├───bpn_xor
├───color_conversion
├───DoubleBuf        - Double Buffering
├───icc_parser
├───icc_profiles
├───input_images
├───output_images
├───PinnedMem        - Pinned Memory
├───RGBInputs        - Baseline
├───Test
├───third_party
│   └───Little-CMS-master
└───UnifiedMem       - Unified Memory
## Test 
Generates bitmap test images: R, G, B, Gray 256 x 1

Output: 256 x 1 bitmaps 
> ./test
<img width="400" alt="Screenshot 2026-11-25 at 6 09 15 PM" src="https://github.com/user-attachments/assets/01d03fdc-9d2f-417c-9d79-410c27f604d4" />

## RGBInputs - Baseline 
The baseline implementation that is compared against by the other implementations.

> ./rgb --all ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/ClayRGB-elle-V4-g22.icc | grep '^BENCH' | cut -f2- | tee baseline_rgb_results.tsv
> ./rgb --all ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/APTEC_Offset_Coated_LinearCTV_2025.icc | grep '^BENCH' | cut -f2- | tee baseline_cmyk_results.tsv

## UnifiedMem 
Next best thing to exercising GMAC (recommend library). \
Clone of RGBInputs project with use of UnifiedMemory \
Changed bitmap load into ReadBmpInfo(), ReadBmp() 

Input: any 24bpp bitmap image not compressed (example provided) \
Output: processed.bmp
> ./unified maxres.bmp
<img width="400"  alt="Screenshot 2026-11-25 at 6 06 45 PM" src="https://github.com/user-attachments/assets/5cacaf96-1736-417f-a4d6-6e0120a128a6" />

## PinnedMem
Clone of RGBInputs project with use of PinnedMem \
Changed bitmap load into ReadBmpInfo(), ReadBmp()

Input: any 24bpp bitmap image not compressed (example provided) \
Output: processed.bmp
> ./pin snail.bmp
<img width="400" alt="Screenshot 2026-11-25 at 6 07 20 PM" src="https://github.com/user-attachments/assets/3e6e1453-b9ef-4d66-b2db-dec0563d0e8c" />

## DoubleBuffer
Clone of PinnedMem project to implement CoddyKit's code. \
Changed bitmap load into ReadBmpInfo(), ReadBmp() \

Input: any 24bpp bitmap image not compressed (example provided) \
Output: processed.bmp
> ./doublebuf large_sky.bmp 1920x1280 (7.3MB) \
<img width="461" height="752" alt="Screenshot 2026-11-28 at 5 27 04 PM" src="https://github.com/user-attachments/assets/4225bdb5-6c36-4d97-a1c1-ff4e49f1208d" />

## Parallel BPN by geromidg
Modified project to serve our configuration (RGB) \
Improved accuracy with less nodes ? \

#define NETWORK_CONFIGURATION {3, 1000, 3} \
<img width="574" height="252" alt="Screenshot 2026-11-27 at 6 56 37 PM" src="https://github.com/user-attachments/assets/c9584848-5b4e-4bf0-89ee-464e77d3800d" />

#define NETWORK_CONFIGURATION {3, 600, 3} \
<img width="243" height="132" alt="Screenshot 2026-11-27 at 6 49 07 PM" src="https://github.com/user-attachments/assets/b4d72ae1-74e5-42ba-bcd0-12e00a073aed" />

## BPN_xor
Edited to support 3 inputs and 3 output \
> ./bpn maxres.bmp
<img width="637" height="712" alt="Screenshot 2026-12-16 at 7 35 40 PM" src="https://github.com/user-attachments/assets/587795c8-a238-4594-bf36-2acab8c1424d" />

<img width="606" height="808" alt="Screenshot 2026-12-16 at 7 35 51 PM" src="https://github.com/user-attachments/assets/d6c3e2de-fe3d-4e34-87bb-0c09f06af2a3" />

Processed.bmp \
<img width="400" alt="Screenshot 2026-12-16 at 7 35 51 PM" src="https://github.com/user-attachments/files/36475122/processed.bmp"/>


## BPN 
Reviving BPN-main code for CPU. \
To train, use below command
> ./bpn
<img width="479" height="330" alt="Screenshot 2026-12-12 at 3 49 21 PM" src="https://github.com/user-attachments/assets/e755a537-189a-4019-b23a-944e6ca3c304" />

To train, then process image
> ./bpn maxres.bmp

<img width="649" height="1021" alt="Screenshot 2026-12-12 at 4 01 38 PM" src="https://github.com/user-attachments/assets/cad73bde-8b2b-400b-9c7b-1afb32c81a1f" />



# Reference
1. Stephen Smith's Blog, Playing with CUDA on My NVIDIA Jetson Nano, June 20, 2020
https://smist08.wordpress.com/2019/04/03/playing-with-cuda-on-my-nvidia-jetson-nano/

2. NNC Color Mapping \
https://library.imaging.org/cic/articles/1/1/art00010

3. Variable Rectilinear interpolation \
https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/RP-0-69/2210.pdf

4. TIFF Target C++ code \
https://github.com/yeuchi/ColorVolumeTargets

5. Colorbration - color space conversions
https://github.com/yeuchi/colorbration/tree/master/android

6. Parallel training BPN by geromidg, Github
https://github.com/geromidg/backpropagation_cuda

7. Double Buffer Example, Coddykit
https://www.coddykit.com/courses/learn_cuda/the-double-buffering-pipeline-12275510

8. C++ Neural Netowrks and Fuzzy Logic by Valluru Rao
https://people.ece.ubc.ca/msucu/documents/programming/C++%20neural%20networks%20and%20fuzzy%20logic.pdf


