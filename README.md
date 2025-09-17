CUDA Stream Compaction
======================

**University of Pennsylvania, CIS 565: GPU Programming and Architecture, Project 2**

* Sirui Zhu
  * [LinkedIn](https://www.linkedin.com/in/sirui-zhu-28a24a260/)
* Tested on: Windows 11, i7-13620H, RTX 4060 (Personal)

# Project Description

This project implements different approaches to **exclusive prefix-sum (scan)** and **stream compaction** using CUDA.  
The goal is to explore the efficiency of various parallel algorithms compared to a sequential CPU baseline,and each method is tested on both power-of-two and non-power-of-two array sizes.

## Features

### CPU Scan
A simple sequential implementation of exclusive prefix-sum used for correctness validation and as a baseline for performance.  
- Runs in **O(n)** work and **O(n)** step complexity.  
- Serves as the “ground truth” against which GPU implementations are compared.  

### Naive GPU Scan
Implements an exclusive prefix-sum using the **up-sweep / down-sweep** style approach.  
- At each iteration `d`, threads compute partial sums at increasing step (`2^(d-1)`).  
- Uses **two device buffers** (`devA`, `devB`) that swap after each iteration to hold intermediate results.  
- Using`cudaDeviceSynchronize()`to ensure correctness across kernel launches.  
- After all iterations, results are copied back to the host, with the first element set to `0` to ensure exclusivity.  
- Work complexity is **O(n log n)**, since all elements are rewritten at every depth.  

### Work-Efficient GPU Scan
A more optimized implementation of scan using the **Blelloch parallel scan algorithm**.  
- Pads the input to the next power-of-two size for efficient binary tree traversal.  
- **Up-sweep** builds partial sums across the tree until the root contains the total sum.  
- Sets the root to `0`, then performs the **down-sweep** to distribute prefix sums back down the tree.  
- Runs in **O(n)** work and **O(log n)** depth, making it much more efficient than the naive scan.  
- Handles both **power-of-two and non-power-of-two** input sizes correctly.  

### Stream Compaction
Builds on the work-efficient scan to remove unwanted elements (e.g., zeros) from an array.  
- Step 1: **Map to boolean** → transforms input into a 0/1 array indicating valid elements.  
- Step 2: **Scan** → exclusive prefix-sum over the boolean array produces write indices for valid elements.  
- Step 3: **Scatter** → writes only the valid elements to the output buffer using the computed indices.  
- Returns the count of remaining elements by combining the last values of the boolean and index arrays.  
- Efficiently compresses arrays in parallel with correct ordering preserved.  

### Thrust Scan
Uses the high-level **Thrust library** to run `thrust::exclusive_scan` on the GPU.  
- Provides a highly optimized, production-ready implementation.  
- Serves as a performance and correctness comparison against the custom naive and work-efficient implementations.  

## Performance Analysis

### Block Size (with Array Size = 1 << 23)

| Implementation         | Block Size = 128 | Block Size = 64 | Block Size = 32 |
|------------------------|------------------|-----------------|-----------------|
| **Naive Scan (Power of 2)**    | 7.71331 ms       | 8.90992 ms      | 13.3062 ms     |
| **Naive Scan (Non-Power of 2)**| 7.60579 ms       | 7.78397 ms      | 13.5380 ms     |
| **Work-Efficient Scan (Power of 2)** | 2.99248 ms       | 3.06944 ms      | 4.31466 ms     |
| **Work-Efficient Scan (Non-Power of 2)** | 2.02752 ms       | 2.16781 ms      | 2.08486 ms     |

- **Naive Scan**: Block size 128 achieved the lowest runtime for both power-of-two (7.71 ms) and non-power-of-two (7.60 ms) inputs.  
- **Work-Efficient Scan**: Block size 128 also performed best, with 2.99 ms (power-of-two) and 2.03 ms (non-power-of-two).  
- Smaller block sizes (64, 32) resulted in noticeably slower runtimes.
- Therefore, the optimized block size for this GPU is **128 threads** per block.