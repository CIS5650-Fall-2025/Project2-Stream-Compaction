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

### CPU Scan (Reference)
A simple sequential implementation of exclusive prefix-sum used for correctness validation and as a baseline for performance.  
- Runs in **O(n)** work and **O(n)** step complexity.  
- Serves as the “ground truth” against which GPU implementations are compared.  
- Provides useful timing benchmarks for analyzing GPU acceleration.  

---

### Naive GPU Scan
Implements an exclusive prefix-sum using the **up-sweep / down-sweep** style approach.  
- At each iteration `d`, threads compute partial sums at increasing strides (`2^(d-1)`).  
- Uses **two device buffers** (`devA`, `devB`) that swap after each iteration to hold intermediate results.  
- Explicit synchronization (`cudaDeviceSynchronize()`) ensures correctness across kernel launches.  
- After all iterations, results are copied back to the host, with the first element set to `0` to ensure exclusivity.  
- Work complexity is **O(n log n)**, since all elements are rewritten at every depth.  

---

### Work-Efficient GPU Scan
A more optimized implementation of scan using the **Blelloch parallel scan algorithm**.  
- Pads the input to the next power-of-two size for efficient binary tree traversal.  
- **Up-sweep (reduce) phase** builds partial sums across the tree until the root contains the total sum.  
- Sets the root to `0`, then performs the **down-sweep phase** to distribute prefix sums back down the tree.  
- Runs in **O(n)** work and **O(log n)** depth, making it much more efficient than the naive scan.  
- Handles both **power-of-two and non-power-of-two** input sizes correctly.  

---

### Stream Compaction
Builds on the work-efficient scan to remove unwanted elements (e.g., zeros) from an array.  
- Step 1: **Map to boolean** → transforms input into a 0/1 array indicating valid elements.  
- Step 2: **Scan** → exclusive prefix-sum over the boolean array produces write indices for valid elements.  
- Step 3: **Scatter** → writes only the valid elements to the output buffer using the computed indices.  
- Returns the count of remaining elements by combining the last values of the boolean and index arrays.  
- Efficiently compresses arrays in parallel with correct ordering preserved.  

---

### Thrust Scan
Uses the high-level **Thrust library** to run `thrust::exclusive_scan` on the GPU.  
- Provides a highly optimized, production-ready implementation.  
- Serves as a performance and correctness comparison against the custom naive and work-efficient implementations.  
- Highlights the trade-off between writing custom kernels (educational, flexible) and using well-tested libraries (faster, less error-prone).  

---