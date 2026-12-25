# EE5351 Team Project - Color Mapping
Course: Applied Parallel Programming, University of Minnesota \
Instructor: Prof. John Sartori (jsartori@umn.edu) \
Teaching Assistant: Tonushree Dutta (dutta085@umn.edu) \
Team Members: Amber Deslauriers(desla042@umn.edu), Miles Olson (ols00122@umn.edu), Chi Yeung (yeun0007@umn.edu) \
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
Input: any 24bpp bitmap image not compressed (example provided) \
Output: processed.bmp
> ./unified ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/ClayRGB-elle-V4-g22.icc
<img width="1228" height="442" alt="Screenshot 2026-12-17 at 7 39 56 PM" src="https://github.com/user-attachments/assets/355105f3-e37d-42ee-b52c-c65eaa5ec210" />

## PinnedMem
Input: any 24bpp bitmap image not compressed (example provided) \
Output: processed.bmp
> ./pin ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/ClayRGB-elle-V4-g22.icc
<img width="1232" height="426" alt="Screenshot 2026-12-17 at 7 41 46 PM" src="https://github.com/user-attachments/assets/704dc72c-1ed5-41b5-9945-c1d36200e0a7" />

## DoubleBuffer
Clone of PinnedMem project to implement CoddyKit's code. \
Changed bitmap load into ReadBmpInfo(), ReadBmp() \

Input: any 24bpp bitmap image not compressed (example provided) \
Output: processed.bmp
> ./doublebuf ../input_images/large_sky.bmp  
<img width="461" height="752" alt="Screenshot 2026-11-28 at 5 27 04 PM" src="https://github.com/user-attachments/assets/4225bdb5-6c36-4d97-a1c1-ff4e49f1208d" />

## BPN_xor
Baseline GPU edited to support 3 inputs and 3 output (hidden layer 4) 
> ./bpn ../input_images/maxres.bmp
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

6. Thoenig Adrian Neural networks Cuda Tutorial, YouTube
https://github.com/ThoenigAdrian/NeuralNetworksCudaTutorial/tree/main
https://www.youtube.com/watch?v=mzTBlIXKV5E

7. Double Buffer Example, Coddykit
https://www.coddykit.com/courses/learn_cuda/the-double-buffering-pipeline-12275510

8. C++ Neural Netowrks and Fuzzy Logic by Valluru Rao
https://people.ece.ubc.ca/msucu/documents/programming/C++%20neural%20networks%20and%20fuzzy%20logic.pdf


