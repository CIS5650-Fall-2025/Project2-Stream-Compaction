#include <cuda.h>
#include <cuda_runtime.h>
#include "common.h"
#include "efficient.h"

namespace StreamCompaction {
    namespace Efficient {
        using StreamCompaction::Common::PerformanceTimer;
        PerformanceTimer& timer()
        {
            static PerformanceTimer timer;
            return timer;
        }

        /**
         * Performs prefix-sum (aka scan) on idata, storing the result into odata.
         */
        __global__ void UpSweepKernel(int n, int d, int* data) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int step = powf(2, (d+1));
            int prevStep = powf(2, (d));
            int k = idx * step;
            int targetK = k + step - 1;
            if (targetK < n) {
                data[targetK] += data[k + prevStep - 1];
            }
        }
        __global__ void DownSweepKernel(int n, int d, int* data) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int step = 1 << (d + 1);
            int prevStep = powf(2, (d));
            int k = idx * step;
            int targetK = k + step - 1;
            if (targetK < n) {
                int t = data[k + prevStep - 1];
                data[k + prevStep - 1] = data[targetK];
                data[targetK] += t;
            }
        }

        void scan(int n, int *odata, const int *idata, bool shouldTime) {
            // TODO
            int nextPowOf2 = powf(2, ilog2ceil(n)); //next power of 2 of n
            int* devA;
            cudaMalloc((void**)&devA, nextPowOf2 * sizeof(int));
            cudaMemcpy(devA, idata, n * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemset(devA + n, 0, (nextPowOf2 - n) * sizeof(int));

            dim3 blockSize(128);

            if(shouldTime) timer().startGpuTimer();
            for (int d = 0; d <= ilog2ceil(nextPowOf2); ++d) {
                int newN = nextPowOf2 / (int)powf(2, d + 1);
                dim3 blocks((newN + blockSize.x - 1) / blockSize.x);
                UpSweepKernel << <blocks, blockSize >> > (nextPowOf2, d, devA);
                cudaDeviceSynchronize();
            }

            cudaMemset(devA + nextPowOf2 - 1, 0, sizeof(int));

            for (int d = ilog2ceil(nextPowOf2) - 1; d >= 0; --d) {
                int newN = nextPowOf2 / (int)powf(2, d + 1);
                dim3 blocks((newN + blockSize.x - 1) / blockSize.x);
                DownSweepKernel << <blocks, blockSize >> > (nextPowOf2, d, devA);
                cudaDeviceSynchronize();
            }
            if (shouldTime) timer().endGpuTimer();
            cudaMemcpy(odata, devA, n * sizeof(int), cudaMemcpyDeviceToHost);

            cudaFree(devA);
        }

        /**
         * Performs stream compaction on idata, storing the result into odata.
         * All zeroes are discarded.
         *
         * @param n      The number of elements in idata.
         * @param odata  The array into which to store elements.
         * @param idata  The array of elements to compact.
         * @returns      The number of elements remaining after compaction.
         */
        int compact(int n, int *odata, const int *idata) {
            // TODO
            int* devA;
            int* devB;
            int* dev_bool;
            int* dev_indices;
            cudaMalloc((void**)&devA, n * sizeof(int));
            cudaMalloc((void**)&devB, n * sizeof(int));
            cudaMalloc((void**)&dev_bool, n * sizeof(int));
            cudaMalloc((void**)&dev_indices, n * sizeof(int));
            cudaMemcpy(devA, idata, n * sizeof(int), cudaMemcpyHostToDevice);

            dim3 blockSize(128);
            dim3 blocks((n + blockSize.x - 1) / blockSize.x);
            timer().startGpuTimer();
            //make array of bools
            StreamCompaction::Common::kernMapToBoolean << <blocks, blockSize >> > (n, dev_bool, devA);

            //scan
            scan(n, dev_indices, dev_bool, false);

            //scatter
            StreamCompaction::Common::kernScatter << <blocks, blockSize >> > (n, devB, devA, dev_bool, dev_indices);

            timer().endGpuTimer();

            int dev_bool_last_element, dev_indices_last_element;
            cudaMemcpy(&dev_bool_last_element, dev_bool + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&dev_indices_last_element, dev_indices + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
            int counter = dev_bool_last_element + dev_indices_last_element;

            cudaMemcpy(odata, devB, counter * sizeof(int), cudaMemcpyDeviceToHost);

            cudaFree(devA);
            cudaFree(devB);
            cudaFree(dev_bool);
            cudaFree(dev_indices);

            return counter;
        }
    }
}
