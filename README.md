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
The Naive scan is a straightforward parallel implementation that computes prefix sums using multiple passes with increasing strides.  
- At each iteration d, threads compute partial sums at increasing step (2^(d-1)).  
- Uses **two device buffers** (devA, devB) that swap after each iteration to hold intermediate results.  
- Using cudaDeviceSynchronize() to ensure correctness across kernel launches.  
- After all iterations, results are copied back to the host, with the first element set to 0 to ensure exclusivity.  
- Work complexity is **O(n log n)**, since all elements are rewritten at every depth.  

### Work-Efficient GPU Scan
A more optimized implementation of scan using the **Blelloch parallel scan algorithm**.  
- Pads the input to the next power-of-two size for efficient binary tree traversal.  
- **Up-sweep** builds partial sums across the tree until the root contains the total sum.  
- Sets the root to 0, then performs the **down-sweep** to distribute prefix sums back down the tree.  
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
Uses the high-level Thrust library to run thrust::exclusive_scan on the GPU.  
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

### Array Size
![Scan Performance vs Array Size](ArraySize.png)

When comparing performance across increasing array sizes (2^16 to 2^23), each scan implementation demonstrates distinct scaling behavior and bottlenecks:

#### CPU Scan  
The CPU version is the simplest one: it just loops through the array one element at a time. This means it does **O(n)** work but has no parallelism. As the array size grows, the runtime grows almost perfectly linearly, reaching ~15 ms at 2^23. The main bottleneck here is computation since everything happens sequentially. This works fine for small arrays, but it quickly falls behind compared to the GPU versions.  

#### Naive GPU Scan  
The Naive GPU scan improves over the CPU by letting many threads work in parallel, but the algorithm itself is inefficient. At each pass, every element is rewritten, and this happens for **log₂(n)** passes. This adds up to **O(n log n)** total work. Two buffers are swapped back and forth every pass, and synchronization is needed between iterations. The result is lots of redundant computation and heavy global memory traffic. It can beat the CPU for smaller arrays, but as the size grows, the wasted work makes it much slower than more optimized scans.  

#### Work-Efficient GPU Scan  
The Work-Efficient scan improves on the Naive version by avoiding a lot of wasted work. It only does about O(n) total operations, which makes it scale much better for large arrays. In practice, it runs faster than the Naive scan once the input gets big enough. The main drawback is that its memory access pattern is not always ideal — threads sometimes read and write from scattered locations instead of lined-up ones. Since the actual math per thread is very small, the performance ends up limited by memory bandwidth, rather than by computation. This makes it efficient, but still not as fast as Thrust.

#### Thrust Scan  
Thrust is by far the fastest method. Even with very large arrays like 2^23, it finishes in under 1 ms. It’s a library function that is highly optimized for the GPU. It seems to make very efficient use of memory and parallelism, so the runtime ends up being limited only by how fast data can be moved in and out of GPU memory. The math itself is so quick that memory bandwidth is the main bottleneck.

## Test Output (blocksize = 128, arraysize = 1 << 23)

```
****************
** SCAN TESTS **
****************
    [  43  33  42  12  32  37  32  13  10  20  37   6  17 ...   2   0 ]
==== cpu scan, power-of-two ====
   elapsed time: 13.384ms    (std::chrono Measured)
    [   0  43  76 118 130 162 199 231 244 254 274 311 317 ... 205512735 205512737 ]
==== cpu scan, non-power-of-two ====
   elapsed time: 14.9413ms    (std::chrono Measured)
    [   0  43  76 118 130 162 199 231 244 254 274 311 317 ... 205512673 205512693 ]
    passed
==== naive scan, power-of-two ====
   elapsed time: 8.56035ms    (CUDA Measured)
    passed
==== naive scan, non-power-of-two ====
   elapsed time: 8.88022ms    (CUDA Measured)
    passed
==== work-efficient scan, power-of-two ====
   elapsed time: 2.5047ms    (CUDA Measured)
    passed
==== work-efficient scan, non-power-of-two ====
   elapsed time: 2.1801ms    (CUDA Measured)
    passed
==== thrust scan, power-of-two ====
   elapsed time: 0.925696ms    (CUDA Measured)
    passed
==== thrust scan, non-power-of-two ====
   elapsed time: 1.0856ms    (CUDA Measured)
    passed

*****************************
** STREAM COMPACTION TESTS **
*****************************
    [   1   3   2   2   2   3   2   1   2   2   1   2   1 ...   0   0 ]
==== cpu compact without scan, power-of-two ====
   elapsed time: 21.1336ms    (std::chrono Measured)
    [   1   3   2   2   2   3   2   1   2   2   1   2   1 ...   1   1 ]
    passed
==== cpu compact without scan, non-power-of-two ====
   elapsed time: 20.2159ms    (std::chrono Measured)
    [   1   3   2   2   2   3   2   1   2   2   1   2   1 ...   2   1 ]
    passed
==== cpu compact with scan ====
   elapsed time: 50.2771ms    (std::chrono Measured)
    [   1   3   2   2   2   3   2   1   2   2   1   2   1 ...   1   1 ]
    passed
==== work-efficient compact, power-of-two ====
   elapsed time: 11.0327ms    (CUDA Measured)
    passed
==== work-efficient compact, non-power-of-two ====
   elapsed time: 5.73254ms    (CUDA Measured)
    passed

```