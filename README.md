CUDA Stream Compaction
======================

**University of Pennsylvania, CIS 565: GPU Programming and Architecture, Project 2**

 Cindy Wei  
**Tested on:** Lenovo Legion Pro 5 16IRX9 (Personal)

- **OS:** Windows 11 Home (Version 23H2, Build 22631.3447)
- **CPU:** Intel Core i7-13700HX @ 2.10 GHz (20 cores, 28 threads)
- **RAM:** 16 GB DDR5
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM)

# Overview
This project implements parallel scan algorithms and stream compaction on both CPU and GPU. The implementations include CPU baseline versions, naive GPU scan, work-efficient GPU scan, and Thrust library implementation for performance comparison.

## Features Implemented
- **CPU Scan**: Sequential exclusive prefix sum implementation
- **CPU Stream Compaction**: Both with and without scan approaches
- **Naive GPU Scan**: Parallel scan implementation using global memory
- **Work-Efficient GPU Scan**: Optimized parallel scan with up-sweep and down-sweep
- **Thrust Scan**: Wrapper for Thrust library's exclusive_scan
- **GPU Stream Compaction**: Using work-efficient scan with map and scatter operations
# Implementation Details

## CPU Implementations
- **Scan**: Sequential for-loop implementation with O(n) complexity
- **Compact Without Scan**: Direct filtering without using scan
- **Compact With Scan**: Using scan for index calculation and scatter

## GPU Implementations
- **Naive Scan**: Multiple kernel invocations with global memory swapping
- **Work-Efficient Scan**: Single kernel with up-sweep and down-sweep phases
- **Thrust Scan**: Wrapper around thrust::exclusive_scan
- **Efficient Compact**: Boolean mapping, scanning, and scattering

# Sample Output

```
****************
** SCAN TESTS **
****************
    [  15  42  45   9  40  34   3  42  25  11  43  15   7 ...   3   0 ]
==== cpu scan, power-of-two ====
   elapsed time: 0.0011ms    (std::chrono Measured)
    [   0  15  57 102 111 151 185 188 230 255 266 309 324 ... 6146 6149 ]
==== cpu scan, non-power-of-two ====
   elapsed time: 0.0007ms    (std::chrono Measured)
    [   0  15  57 102 111 151 185 188 230 255 266 309 324 ... 6092 6100 ]
    passed
==== naive scan, power-of-two ====
   elapsed time: 1.21331ms    (CUDA Measured)
    passed
==== naive scan, non-power-of-two ====
   elapsed time: 0.657088ms    (CUDA Measured)
    passed
==== work-efficient scan, power-of-two ====
   elapsed time: 1.25238ms    (CUDA Measured)
    passed
==== work-efficient scan, non-power-of-two ====
   elapsed time: 0.911456ms    (CUDA Measured)
    passed
==== thrust scan, power-of-two ====
   elapsed time: 34.5679ms    (CUDA Measured)
    passed
==== thrust scan, non-power-of-two ====
   elapsed time: 1.38314ms    (CUDA Measured)
    passed

*****************************
** STREAM COMPACTION TESTS **
*****************************
    [   1   0   1   1   2   0   3   2   1   1   1   1   1 ...   3   0 ]
==== cpu compact without scan, power-of-two ====
   elapsed time: 0.0013ms    (std::chrono Measured)
    [   1   1   1   2   3   2   1   1   1   1   1   3   3 ...   1   3 ]
    passed
==== cpu compact without scan, non-power-of-two ====
   elapsed time: 0.0011ms    (std::chrono Measured)
    [   1   1   1   2   3   2   1   1   1   1   1   3   3 ...   2   3 ]
    passed
==== cpu compact with scan ====
   elapsed time: 0.0058ms    (std::chrono Measured)
    [   1   1   1   2   3   2   1   1   1   1   1   3   3 ...   1   3 ]
    passed
==== work-efficient compact, power-of-two ====
   elapsed time: 1.13632ms    (CUDA Measured)
    passed
==== work-efficient compact, non-power-of-two ====
   elapsed time: 0.869856ms    (CUDA Measured)
    passed
```
# Performance Analysis

## Block Size Optimization
I tested various block sizes (64, 128, 256, 512) for each GPU implementation and found that **128 threads per block** provided the optimal performance across all implementations. This block size maximized occupancy while minimizing memory bank conflicts on my GPU architecture.

## Performance Comparison

### Scan Algorithm Performance
![Scan Performance Comparison](scan_performance.png)

**CPU vs GPU Performance:**
- **CPU Scan**: Demonstrated exceptional performance for small arrays (0.0011ms for 256 elements)
- **Naive GPU Scan**: Showed reasonable performance (1.21331ms for power-of-two)
- **Work-Efficient GPU Scan**: Performed similarly to naive (1.25238ms)
- **Thrust Implementation**: Exhibited significant performance variation (34.5679ms vs 1.38314ms)

**Key Observations:**
- CPU outperforms GPU by **3 orders of magnitude** for small arrays (256 elements)
- Both naive and work-efficient GPU implementations show similar performance characteristics
- Thrust shows unexpected performance degradation for power-of-two arrays

### Stream Compaction Performance  
![Compaction Performance](compaction_performance.png)

**Performance Comparison:**
- **CPU Compact Without Scan**: Most efficient (0.0013ms)
- **CPU Compact With Scan**: Slightly slower due to additional operations (0.0058ms)
- **GPU Efficient Compact**: Consistent performance (~1.0ms range)

### Naive vs Efficient Scan Comparison
![Block Inference](block_inference.png)

**Comparison Insights:**
- Both implementations show similar scaling characteristics
- Work-efficient scan shows marginal improvements for certain array sizes
- Memory access patterns appear to be the primary performance determinant

## Performance Bottlenecks Analysis

### Memory I/O Bound Operations
The primary bottleneck for all GPU implementations is **memory bandwidth**, not computation:

1. **Global Memory Accesses**: Both naive and work-efficient scans require multiple passes over global memory
2. **Memory Coalescing**: Suboptimal access patterns in the naive implementation
3. **PCIe Transfer Overhead**: Data movement between host and device

### Why GPU Underperforms for Small Arrays:
1. **Kernel Launch Overhead**: Fixed latency per kernel invocation (~10-100μs)
2. **Underutilization**: Small arrays don't saturate GPU parallelism
3. **Memory Transfer Costs**: PCIe bandwidth limitations dominate small workloads

### Thrust Performance Anomaly
The significant performance difference between power-of-two (34.5679ms) and non-power-of-two (1.38314ms) arrays suggests:
- Internal algorithm selection based on input characteristics
- Memory allocation and initialization overhead
- Potential warm-up effects during first invocation

## Scaling Behavior Analysis

### CPU Scaling Characteristics
- **Linear time complexity**: O(n) scaling with array size
- **Cache-friendly**: Sequential access patterns maximize cache utilization
- **Consistent performance**: Predictable scaling across different array sizes

### GPU Scaling Characteristics
- **Better scaling for large arrays**: Parallel architecture advantages emerge
- **Crossover point**: GPU expected to outperform CPU around 10,000-100,000 elements
- **Memory-bound limitation**: Theoretical speedup limited by memory bandwidth

## Optimization Insights

### Immediate Improvements Identified
1. **Shared Memory Utilization**: Could reduce global memory accesses by 50-70%
2. **Bank Conflict Reduction**: Optimizing memory access patterns
3. **Kernel Fusion**: Combining map-scan-scatter operations for compaction

### Architectural Considerations
1. **Memory Hierarchy**: GPU caches less effective for scan patterns than CPU sequential access
2. **Parallelism Utilization**: Small arrays underutilize GPU resources
3. **Theoretical vs Actual**: Memory constraints prevent reaching theoretical parallel speedup

## Answers to Specific Questions

### Block Size Optimization
The optimal block size of **128 threads** was determined through empirical testing across multiple array sizes. This configuration balanced occupancy requirements with memory access efficiency.

### Performance Bottlenecks
The primary bottleneck is **memory I/O** rather than computation:
- **Naive Scan**: Multiple kernel invocations with global memory swapping
- **Work-Efficient Scan**: Better locality but still memory-bound
- **Thrust**: Internal memory management overhead

### Thrust Implementation Analysis
The performance anomaly suggests Thrust uses different internal algorithms based on input size and alignment characteristics. The significant overhead for power-of-two arrays may indicate:
- Specialized memory allocation patterns
- Algorithm selection heuristics
- Initialization costs for certain array configurations

