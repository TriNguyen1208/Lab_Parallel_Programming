#include <stdio.h>
#include <cub/cub.cuh>

#define CHECK(call)\
{\
	const cudaError_t error = call;\
	if (error != cudaSuccess)\
	{\
		fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__);\
		fprintf(stderr, "code: %d, reason: %s\n", error,\
				cudaGetErrorString(error));\
		exit(EXIT_FAILURE);\
	}\
}

struct GpuTimer
{
	cudaEvent_t start;
	cudaEvent_t stop;

	GpuTimer()
	{
		cudaEventCreate(&start);
		cudaEventCreate(&stop);
	}

	~GpuTimer()
	{
		cudaEventDestroy(start);
		cudaEventDestroy(stop);
	}

	void Start()
	{
		cudaEventRecord(start, 0);
		cudaEventSynchronize(start);
	}

	void Stop()
	{
		cudaEventRecord(stop, 0);
	}

	float Elapsed()
	{
		float elapsed;
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(&elapsed, start, stop);
		return elapsed;
	}
};

#define N_RUNS 10      // timed runs per version (after 1 warm-up run)
#define N_VERSIONS 10  // kernel types 1..10

const char *versionNames[N_VERSIONS + 1] =
{
	"v0 host",
	"v1 naive",
	"v2 compact threads",
	"v3 sequential addr",
	"v4 coarsened",
	"v5 + warp shuffle",
	"v6a race (wrong!)",
	"v6b atomic / block",
	"v6c atomic / warp",
	"CUB DeviceReduce::Sum",
	"v6d atomic / element"
};

// ---------------------------------------------------------------------------
// v1: naive - interleaved pairs, "threadIdx.x % stride"
//     Each block reduces 2 * blockDim.x elements; result -> partial[blockIdx.x]
// ---------------------------------------------------------------------------
__global__ void reduceV1_naive(int *in, int *partial, int n)
{
	int start = blockIdx.x * 2 * blockDim.x; 
	int i = start + 2 * threadIdx.x; 
	for (int stride = 1; stride <= blockDim.x; stride *= 2){
		if (threadIdx.x % stride == 0){
			if (i + stride < n)
				in[i] += in[i + stride];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
		partial[blockIdx.x] = in[start];
}

// ---------------------------------------------------------------------------
// v2: reduce divergence - active threads are packed at the front
// ---------------------------------------------------------------------------
__global__ void reduceV2_compact(int *in, int *partial, int n)
{
	int start = blockIdx.x * blockDim.x * 2;
	for (int stride = 1; stride <= blockDim.x; stride *= 2){
		int i = start + threadIdx.x * 2 * stride;
		if (threadIdx.x < blockDim.x / stride)
		{
			if (i + stride < n)
				in[i] += in[i + stride];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
		partial[blockIdx.x] = in[start];
}

// ---------------------------------------------------------------------------
// v3: sequential addressing - stride halves, thread t pairs t with t + stride
// ---------------------------------------------------------------------------
__global__ void reduceV3_sequential(int *in, int *partial, int n)
{
	int start = blockIdx.x * 2 * blockDim.x;
	int i = start + threadIdx.x;
	for (int stride = blockDim.x; stride > 0; stride /= 2){
		if (threadIdx.x < stride){
			if (i + stride < n)
				in[i] += in[i + stride];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
		partial[blockIdx.x] = in[start];
}

// ---------------------------------------------------------------------------
// v4: thread coarsening - grid-stride loop sums many elements into a register,
//     then a sequential-addressing tree over blockDim.x values.
//     Launch with a SMALL grid (e.g. 4 x #SMs blocks).
// ---------------------------------------------------------------------------
__global__ void reduceV4_coarsened(int *in, int *partial, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x; 
	int totalThreads = gridDim.x * blockDim.x; 
	int sum = 0;
	for (int k = gid; k < n; k += totalThreads)
		sum += in[k];

	in[gid] = sum; 
	__syncthreads();
	
	for (int stride = blockDim.x / 2; stride > 0; stride /= 2){
		if (threadIdx.x < stride){
			in[gid] += in[gid + stride];
		}
		__syncthreads();
	}

	if (threadIdx.x == 0)
		partial[blockIdx.x] = in[blockIdx.x * blockDim.x];
}

// ---------------------------------------------------------------------------
// v5: v4 + warp shuffle for the last 64 -> 1 values
//     Requires blockDim.x to be a power of two and >= 64.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int warpReduceSum(int v)
{
	for (int offset = 16; offset > 0; offset /= 2)
		v += __shfl_down_sync(0xffffffff, v, offset);
	return v;
}

__global__ void reduceV5_shuffle(int *in, int *partial, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	int totalThreads = gridDim.x * blockDim.x;
	int sum = 0;
	for (int k = gid; k < n; k += totalThreads)
		sum += in[k];

	in[gid] = sum;
	__syncthreads();

	for (int stride = blockDim.x / 2; stride > 32; stride /= 2){
		if (threadIdx.x < stride)
		{
			in[gid] += in[gid + stride];
		}
		__syncthreads();
	}

	if (threadIdx.x < 32){
		int sum = in[gid] + in[gid + 32]; 
		sum = warpReduceSum(sum);
		if (threadIdx.x == 0)
			partial[blockIdx.x] = sum;
	}
}

// ---------------------------------------------------------------------------
// v6: atomics across blocks
// ---------------------------------------------------------------------------
// v6a: WRONG on purpose - data race on *out
__global__ void reduceV6a_race(int *in, int *out, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	int totalThreads = gridDim.x * blockDim.x;
	int sum = 0;
	for (int k = gid; k < n; k += totalThreads)
		sum += in[k];
	sum = warpReduceSum(sum);
	if (threadIdx.x % 32 == 0)
		*out += sum;
}

// v6b: v5 + one atomicAdd per block - single kernel, no host-side finish
__global__ void reduceV6b_blockAtomic(int *in, int *out, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	int totalThreads = gridDim.x * blockDim.x;
	int sum = 0;
	for (int k = gid; k < n; k += totalThreads)
		sum += in[k];

	in[gid] = sum;
	__syncthreads();

	for (int stride = blockDim.x / 2; stride > 32; stride /= 2){
		if (threadIdx.x < stride){
			in[gid] += in[gid + stride];
		}
		__syncthreads();
	}

	if (threadIdx.x < 32){
		int sum = in[gid] + in[gid + 32];
		sum = warpReduceSum(sum);
		if (threadIdx.x == 0)
			atomicAdd(out, sum);
	}
}

// v6c: warp-only - coarsen -> shuffle -> one atomicAdd per WARP.
//      No in-place writes, no __syncthreads, input is NOT destroyed.
//      Requires blockDim.x to be a multiple of 32.
__global__ void reduceV6c_warpAtomic(int *in, int *out, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	int totalThreads = gridDim.x * blockDim.x;
	int sum = 0;
	for (int k = gid; k < n; k += totalThreads)
		sum += in[k];
	sum = warpReduceSum(sum);
	if (threadIdx.x % 32 == 0)
		atomicAdd(out, sum);
}

// v6d: one atomicAdd per ELEMENT, no reduction at all (expected to be slow)
__global__ void reduceV6d_atomicPerElement(int *in, int *out, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid < n)
		atomicAdd(out, in[gid]);
}

// Block-size requirements of each version (power of two assumed everywhere)
bool blockSizeSupported(int kernelType, int blockSize)
{
	if (kernelType == 5 || kernelType == 7) // v5, v6b: last warp reads in[gid + 32]
		return blockSize >= 64;
	if (kernelType == 6 || kernelType == 8) // v6a, v6c: whole warps
		return blockSize % 32 == 0;
	return true;
}

// ---------------------------------------------------------------------------
// reduce: kernelType 0 = host, 1..9 = device versions (see versionNames)
//   Runs 1 warm-up + N_RUNS timed runs, returns the result,
//   writes the average time (ms) to *avgTime.
//   Device time = kernel + copy result back + host sum of partials (v1-v5).
//   NOT included: the input copy host -> device.
// ---------------------------------------------------------------------------
int reduce(int *in, int n, bool useDevice=false, int blockSize=256,
		int gridMult=4, int kernelType=0, float *avgTime=NULL)
{
	GpuTimer timer;
	float totalTime = 0;
	int result = 0;
	int gridSizeUsed = 0;

	if (useDevice == false)
	{
		for (int run = 0; run <= N_RUNS; run++)   // run 0 = warm-up
		{
			timer.Start();
			result = 0;
			for (int i = 0; i < n; i++)
				result += in[i];
			timer.Stop();
			if (run > 0)
				totalTime += timer.Elapsed();
		}
	}
	else // Use device
	{
		cudaDeviceProp devProp;
		CHECK(cudaGetDeviceProperties(&devProp, 0));

		// Grid size: 1 block per 2*blockSize elements (v1-v3),
		//            small grid of gridMult x #SMs blocks (v4-v6c, CUB slot unused),
		//            1 thread per element (v6d)
		int gridSize = 1;
		if (kernelType >= 1 && kernelType <= 3){
			gridSize = (n + 2 * blockSize - 1) / (2 * blockSize);
		}
		else if (kernelType >= 4 && kernelType <= 8){
			gridSize = gridMult * devProp.multiProcessorCount;
		}
		else if (kernelType == 10){
			gridSize = (n + blockSize - 1) / blockSize;
		}

		gridSizeUsed = gridSize;
		bool hostFinish = (kernelType <= 5);      // v1-v5: host adds the block partials

		// Allocate device memories
		int *d_in, *d_out;
		size_t nBytes = n * sizeof(int);
		CHECK(cudaMalloc(&d_in, nBytes));
		CHECK(cudaMalloc(&d_out, gridSize * sizeof(int)));
		int *partial = (int *)malloc(gridSize * sizeof(int));

		// CUB needs temporary device storage: 1st call asks the size
		void *d_temp = NULL;
		size_t tempBytes = 0;
		if (kernelType == 9)
		{
			CHECK(cub::DeviceReduce::Sum(d_temp, tempBytes, d_in, d_out, n));
			CHECK(cudaMalloc(&d_temp, tempBytes));
		}

		for (int run = 0; run <= N_RUNS; run++)   // run 0 = warm-up
		{
			// Copy data to device memories (restores the input; not timed)
			CHECK(cudaMemcpy(d_in, in, nBytes, cudaMemcpyHostToDevice));
			CHECK(cudaMemset(d_out, 0, gridSize * sizeof(int)));

			timer.Start();
			switch (kernelType)
			{
			case 1: reduceV1_naive<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 2: reduceV2_compact<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 3: reduceV3_sequential<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 4: reduceV4_coarsened<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 5: reduceV5_shuffle<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 6: reduceV6a_race<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 7: reduceV6b_blockAtomic<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 8: reduceV6c_warpAtomic<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			case 9: CHECK(cub::DeviceReduce::Sum(d_temp, tempBytes, d_in, d_out, n)); break;
			case 10: reduceV6d_atomicPerElement<<<gridSize, blockSize>>>(d_in, d_out, n); break;
			}
			CHECK(cudaGetLastError());
			CHECK(cudaDeviceSynchronize());

			// Copy result from device memory (+ finish on host for v1-v5)
			if (hostFinish)
			{
				CHECK(cudaMemcpy(partial, d_out, gridSize * sizeof(int),
						cudaMemcpyDeviceToHost));
				result = 0;
				for (int b = 0; b < gridSize; b++)
					result += partial[b];
			}
			else
			{
				CHECK(cudaMemcpy(&result, d_out, sizeof(int), cudaMemcpyDeviceToHost));
			}
			timer.Stop();
			if (run > 0)
				totalTime += timer.Elapsed();
		}

		// Free memories
		CHECK(cudaFree(d_in));
		CHECK(cudaFree(d_out));
		if (d_temp != NULL)
			CHECK(cudaFree(d_temp));
		free(partial);
	}

	float time = totalTime / N_RUNS;
	printf("Processing time (%s, %s): %f ms\n",
			useDevice == true ? "use device" : "use host",
			versionNames[kernelType], time);
	if (useDevice && kernelType != 9)
		printf("Grid size: %d, block size: %d\n", gridSizeUsed, blockSize);
	if (avgTime != NULL)
		*avgTime = time;
	return result;
}

int main(int argc, char **argv)
{
	// Parameters: ./reduce [blockSize=256] [gridMult=4] [log2n=24]
	int blockSize = 256;   // power of two, 64..1024
	int gridMult = 4;      // v4-v6c: grid = gridMult x #SMs
	int log2n = 24;
	if (argc > 1) blockSize = atoi(argv[1]);
	if (argc > 2) gridMult = atoi(argv[2]);
	if (argc > 3) log2n = atoi(argv[3]);

	int n = (1 << log2n) + 7;  // "+7": not a nice multiple, on purpose
	size_t nBytes = n * sizeof(int);

	cudaDeviceProp devProp;
	CHECK(cudaGetDeviceProperties(&devProp, 0));
	printf("GPU name: %s\n", devProp.name);
	printf("GPU compute capability: %d.%d\n", devProp.major, devProp.minor);
	printf("# SMs: %d\n", devProp.multiProcessorCount);
	printf("n = %d, block size = %d, grid (v4-v6c) = %d x %d SMs\n\n",
			n, blockSize, gridMult, devProp.multiProcessorCount);

	// Allocate memory and input data (values 0..9, so the int sum can't overflow)
	int *in = (int *)malloc(nBytes);
	for (int i = 0; i < n; i++)
		in[i] = rand() % 10;

	float times[N_VERSIONS + 1];
	int results[N_VERSIONS + 1];

	// Reduce on host (correct result)
	results[0] = reduce(in, n, false, blockSize, gridMult, 0, &times[0]);
	int correctResult = results[0];

	// Reduce on device, every version
	bool ran[N_VERSIONS + 1];
	ran[0] = true;
	for (int k = 1; k <= N_VERSIONS; k++)
	{
		ran[k] = blockSizeSupported(k, blockSize);
		if (!ran[k])
		{
			printf("SKIPPED (%s): not supported for block size %d\n\n", versionNames[k], blockSize);
			continue;
		}
		results[k] = reduce(in, n, true, blockSize, gridMult, k, &times[k]);
		if (results[k] == correctResult)
			printf("CORRECT :)\n\n");
		else
			printf("INCORRECT :( got %d, expected %d\n\n", results[k], correctResult);
	}

	// Summary table
	printf("%-24s %10s %10s %10s %10s\n", "version", "time(ms)", "GB/s", "speedup", "check");
	for (int k = 0; k <= N_VERSIONS; k++)
	{
		if (!ran[k])
		{
			printf("%-24s %10s\n", versionNames[k], "skipped");
			continue;
		}
		printf("%-24s %10.3f %10.1f %9.1fx %10s\n", versionNames[k], times[k],
				nBytes / times[k] / 1e6, times[0] / times[k],
				k == 0 ? "ref" : (results[k] == correctResult ? "OK" : "WRONG"));
	}
	printf("\nTime = average of %d runs after 1 warm-up run.\n", N_RUNS);
	printf("GPU time includes copying the result back (and the host sum of partials\n"
			"for v1-v5), but NOT copying the input to the device.\n");

	free(in);
	return 0;
}
