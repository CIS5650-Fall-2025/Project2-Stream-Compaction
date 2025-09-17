#include <cuda.h>
#include <cuda_runtime.h>
#include "common.h"
#include "naive.h"

#include <algorithm> 

namespace StreamCompaction {
    namespace Naive {
        using StreamCompaction::Common::PerformanceTimer;
        PerformanceTimer& timer()
        {
            static PerformanceTimer timer;
            return timer;
        }
        // TODO: __global__

        /**
         * Performs prefix-sum (aka scan) on idata, storing the result into odata.
         */
        __global__ void naiveScanKernel(int n, int* odata, const int* idata, int d) {
            int index = threadIdx.x + (blockIdx.x * blockDim.x);
            if (index >= n) return;

            int offset = 1 << d; // 2^d
            if (index >= offset) {
                odata[index] = idata[index - offset] + idata[index];
            }
            else {
                odata[index] = idata[index];
            }
        }
        void scan(int n, int *odata, const int *idata) {
            timer().startGpuTimer();
            const int blockSize = 128;
            int numBlocks = (n + blockSize - 1) / blockSize;
            int depth = ilog2ceil(n);

            int* dev_buffer1, * dev_buffer2;
            cudaMalloc(&dev_buffer1, n * sizeof(int));
            cudaMalloc(&dev_buffer2, n * sizeof(int));
            cudaMemcpy(dev_buffer1, idata, n * sizeof(int), cudaMemcpyHostToDevice);

            for (int d = 0; d < depth; d++) {
                naiveScanKernel << <numBlocks, blockSize >> > (n, dev_buffer2, dev_buffer1, d);
                checkCUDAError("naiveScanKernel launch failed");
                std::swap(dev_buffer1, dev_buffer2);
            }
            int* inclusive_result = new int[n];
            cudaMemcpy(inclusive_result, dev_buffer1, n * sizeof(int), cudaMemcpyDeviceToHost);
            odata[0] = 0;
            for (int i = 1; i < n; i++) {
                odata[i] = inclusive_result[i - 1];
            }
            cudaFree(dev_buffer1);
            cudaFree(dev_buffer2);
            delete[] inclusive_result;




            timer().endGpuTimer();
        }
    }
}
