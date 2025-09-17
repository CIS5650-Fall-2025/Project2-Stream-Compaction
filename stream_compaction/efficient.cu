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
        __global__ void upSweepKernel(int n, int* data, int d) {
            int index = (blockIdx.x * blockDim.x + threadIdx.x) * (1 << (d + 1));
            if (index >= n) return;

            int leftIndex = index + (1 << d) - 1;
            int rightIndex = index + (1 << (d + 1)) - 1;

            if (rightIndex < n && leftIndex < n) {
                data[rightIndex] += data[leftIndex];
            }
        }

        __global__ void downSweepKernel(int n, int* data, int d) {
            int index = (blockIdx.x * blockDim.x + threadIdx.x) * (1 << (d + 1));
            if (index >= n) return;

            int leftIndex = index + (1 << d) - 1;
            int rightIndex = index + (1 << (d + 1)) - 1;

            if (rightIndex < n && leftIndex < n) {
                int temp = data[leftIndex];
                data[leftIndex] = data[rightIndex];
                data[rightIndex] += temp;
            }
        }

        // helper function for device to device scanning
        void scan_device(int n, int* dev_odata, const int* dev_idata) {
            int rounded_n = 1 << ilog2ceil(n);

            int* dev_work;
            cudaMalloc(&dev_work, rounded_n * sizeof(int));
            checkCUDAError("cudaMalloc failed in scan_device");

            cudaMemcpy(dev_work, dev_idata, n * sizeof(int), cudaMemcpyDeviceToDevice);
            checkCUDAError("cudaMemcpy D2D failed");

            if (rounded_n > n) {
                cudaMemset(dev_work + n, 0, (rounded_n - n) * sizeof(int));
                checkCUDAError("cudaMemset failed");
            }

            int depth = ilog2ceil(rounded_n);
            const int blockSize = 128;

            for (int d = 0; d < depth; d++) {
                int numThreads = rounded_n / (1 << (d + 1));
                int numBlocks = (numThreads + blockSize - 1) / blockSize;

                if (numThreads > 0) {
                    upSweepKernel << <numBlocks, blockSize >> > (rounded_n, dev_work, d);
                    checkCUDAError("upSweepKernel launch failed");
                }
            }

            cudaMemset(dev_work + rounded_n - 1, 0, sizeof(int));
            checkCUDAError("cudaMemset failed");

            for (int d = depth - 1; d >= 0; d--) {
                int numThreads = rounded_n / (1 << (d + 1));
                int numBlocks = (numThreads + blockSize - 1) / blockSize;

                if (numThreads > 0) {
                    downSweepKernel << <numBlocks, blockSize >> > (rounded_n, dev_work, d);
                    checkCUDAError("downSweepKernel launch failed");
                }
            }

            cudaMemcpy(dev_odata, dev_work, n * sizeof(int), cudaMemcpyDeviceToDevice);
            checkCUDAError("cudaMemcpy D2D failed");

            cudaFree(dev_work);
        }

        /**
         * Performs prefix-sum (aka scan) on idata, storing the result into odata.
         */
        void scan(int n, int* odata, const int* idata) {
            if (n == 0) {
                odata[0] = 0;
                return;
            }

            timer().startGpuTimer();

            int rounded_n = 1 << ilog2ceil(n);

            int* dev_data;
            cudaMalloc(&dev_data, rounded_n * sizeof(int));
            checkCUDAError("cudaMalloc failed");

            cudaMemcpy(dev_data, idata, n * sizeof(int), cudaMemcpyHostToDevice);
            checkCUDAError("cudaMemcpy H2D failed");

            if (rounded_n > n) {
                cudaMemset(dev_data + n, 0, (rounded_n - n) * sizeof(int));
                checkCUDAError("cudaMemset failed");
            }

            int depth = ilog2ceil(rounded_n);
            const int blockSize = 128;

            for (int d = 0; d < depth; d++) {
                int numThreads = rounded_n / (1 << (d + 1));
                int numBlocks = (numThreads + blockSize - 1) / blockSize;

                if (numThreads > 0) {
                    upSweepKernel << <numBlocks, blockSize >> > (rounded_n, dev_data, d);
                    checkCUDAError("upSweepKernel launch failed");
                }
            }

            cudaMemset(dev_data + rounded_n - 1, 0, sizeof(int));
            checkCUDAError("cudaMemset failed");

            for (int d = depth - 1; d >= 0; d--) {
                int numThreads = rounded_n / (1 << (d + 1));
                int numBlocks = (numThreads + blockSize - 1) / blockSize;

                if (numThreads > 0) {
                    downSweepKernel << <numBlocks, blockSize >> > (rounded_n, dev_data, d);
                    checkCUDAError("downSweepKernel launch failed");
                }
            }

            cudaMemcpy(odata, dev_data, n * sizeof(int), cudaMemcpyDeviceToHost);
            checkCUDAError("cudaMemcpy D2H failed");

            cudaFree(dev_data);

            timer().endGpuTimer();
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
        int compact(int n, int* odata, const int* idata) {
            if (n == 0) {
                return 0;
            }

            timer().startGpuTimer();

            const int blockSize = 128;
            const int numBlocks = (n + blockSize - 1) / blockSize;

            int* dev_idata, * dev_bools, * dev_indices, * dev_odata;
            cudaMalloc(&dev_idata, n * sizeof(int));
            cudaMalloc(&dev_bools, n * sizeof(int));
            cudaMalloc(&dev_indices, n * sizeof(int));
            cudaMalloc(&dev_odata, n * sizeof(int));
            checkCUDAError("cudaMalloc failed");

       
            cudaMemset(dev_odata, 0, n * sizeof(int));

            cudaMemcpy(dev_idata, idata, n * sizeof(int), cudaMemcpyHostToDevice);
            checkCUDAError("cudaMemcpy H2D failed");

            StreamCompaction::Common::kernMapToBoolean << <numBlocks, blockSize >> > (n, dev_bools, dev_idata);
            checkCUDAError("kernMapToBoolean launch failed");

            scan_device(n, dev_indices, dev_bools);

            StreamCompaction::Common::kernScatter << <numBlocks, blockSize >> > (
                n, dev_odata, dev_idata, dev_bools, dev_indices
                );
            checkCUDAError("kernScatter launch failed");

            cudaMemcpy(odata, dev_odata, n * sizeof(int), cudaMemcpyDeviceToHost);
            checkCUDAError("cudaMemcpy D2H failed");

            int last_index, last_bool;
            cudaMemcpy(&last_index, dev_indices + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&last_bool, dev_bools + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
            int count = last_index + last_bool;

            cudaFree(dev_idata);
            cudaFree(dev_bools);
            cudaFree(dev_indices);
            cudaFree(dev_odata);

            timer().endGpuTimer();
            return count;
        }
    }
}

