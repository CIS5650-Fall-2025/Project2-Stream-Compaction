#include <cuda.h>
#include <cuda_runtime.h>
#include "common.h"
#include "naive.h"

namespace StreamCompaction {
    namespace Naive {
        using StreamCompaction::Common::PerformanceTimer;
        PerformanceTimer& timer()
        {
            static PerformanceTimer timer;
            return timer;
        }
        // TODO: __global__
        __global__ void  naiveScanKernel(int n, int d, int* odata, const int* idata) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= n) return;
            int powerOf2 = powf(2, (d - 1));
            
            if (idx >= powerOf2) {
                odata[idx] = idata[idx - powerOf2] + idata[idx];
            }
            else odata[idx] = idata[idx];
        }

        /**
         * Performs prefix-sum (aka scan) on idata, storing the result into odata.
         */
        void scan(int n, int *odata, const int *idata) {
            // TODO

            int* devA, * devB;
            cudaMalloc((void**)&devA, n * sizeof(int));
            cudaMalloc((void**)&devB, n * sizeof(int));
            cudaMemcpy(devA, idata, n * sizeof(int), cudaMemcpyHostToDevice);

            dim3 blockSize(128);
            dim3 blocks((n + blockSize.x - 1) / blockSize.x);

            timer().startGpuTimer();

            for (int d = 1; d <= ilog2ceil(n); ++d){
                naiveScanKernel <<<blocks,blockSize>>> (n, d, devB, devA);
                cudaDeviceSynchronize();
                std::swap(devA, devB);
            }
            timer().endGpuTimer();

            cudaMemcpy(odata + 1, devA, (n - 1) * sizeof(int), cudaMemcpyDeviceToHost);
            odata[0] = 0;

            cudaFree(devA);
            cudaFree(devB);
        }
    }
}
