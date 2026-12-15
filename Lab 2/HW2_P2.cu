#include <stdio.h>
#include <stdlib.h>
#include <math.h>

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

#define TILE_WIDTH 32
#define N_RUNS 10        // timed kernel runs (after 1 warm-up run)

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

// Kernel 1: basic matrix multiplication, global memory only
// One thread computes one element C[row][col]
__global__ void matrix_multiplication_kernel1(float *A, float *B, float *C, int m, int n, int k)
{
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	if (row < m && col < k)
	{
		float sum = 0.0f;
		for (int h = 0; h < n; h++)
			sum += A[row * n + h] * B[h * k + col];
		C[row * k + col] = sum;
	}
}

// Kernel 2: tiled matrix multiplication with shared memory
// Requires blockDim = (TILE_WIDTH, TILE_WIDTH)
__global__ void matrix_multiplication_kernel2(float *A, float *B, float *C, int m, int n, int k)
{
	__shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
	__shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

	int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
	int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

	float sum = 0.0f;
	int numTiles = (n + TILE_WIDTH - 1) / TILE_WIDTH;

	for (int t = 0; t < numTiles; t++)
	{
		int aCol = t * TILE_WIDTH + threadIdx.x;
		if (row < m && aCol < n)
			s_A[threadIdx.y][threadIdx.x] = A[row * n + aCol];
		else
			s_A[threadIdx.y][threadIdx.x] = 0.0f;

		int bRow = t * TILE_WIDTH + threadIdx.y;
		if (bRow < n && col < k)
			s_B[threadIdx.y][threadIdx.x] = B[bRow * k + col];
		else
			s_B[threadIdx.y][threadIdx.x] = 0.0f;

		__syncthreads();

		for (int h = 0; h < TILE_WIDTH; h++)
			sum += s_A[threadIdx.y][h] * s_B[h][threadIdx.x];

		__syncthreads();
	}

	if (row < m && col < k)
		C[row * k + col] = sum;
}

void matrix_multiplication(float *A, float *B, float *C, int m, int n, int k,
		bool useDevice = false, dim3 blockSize = dim3(1), int kernelType = 1)
{
	GpuTimer timer;
	float time = 0;

	if (useDevice == false)
	{
		timer.Start();
		for (int i = 0; i < m; i++)
			for (int j = 0; j < k; j++)
			{
				float sum = 0;
				for (int h = 0; h < n; h++)
					sum += A[i * n + h] * B[h * k + j];
				C[i * k + j] = sum;
			}
		timer.Stop();
		time = timer.Elapsed();
	}
	else // Use device
	{
		// Allocate device memories
		float *d_A = NULL, *d_B = NULL, *d_C = NULL;
		size_t sizeA = (size_t)m * n * sizeof(float);
		size_t sizeB = (size_t)n * k * sizeof(float);
		size_t sizeC = (size_t)m * k * sizeof(float);
		CHECK(cudaMalloc(&d_A, sizeA));
		CHECK(cudaMalloc(&d_B, sizeB));
		CHECK(cudaMalloc(&d_C, sizeC));

		// Copy A and B to the device
		CHECK(cudaMemcpy(d_A, A, sizeA, cudaMemcpyHostToDevice));
		CHECK(cudaMemcpy(d_B, B, sizeB, cudaMemcpyHostToDevice));

		// Grid size: one thread per element of C (x = columns, y = rows)
		dim3 gridSize((k + blockSize.x - 1) / blockSize.x,
		              (m + blockSize.y - 1) / blockSize.y);

		// 1 warm-up launch + N_RUNS timed launches (kernel time only)
		for (int run = 0; run <= N_RUNS; run++)
		{
			timer.Start();
			if (kernelType == 1)
				matrix_multiplication_kernel1<<<gridSize, blockSize>>>(d_A, d_B, d_C, m, n, k);
			else
				matrix_multiplication_kernel2<<<gridSize, blockSize>>>(d_A, d_B, d_C, m, n, k);
			CHECK(cudaGetLastError());
			CHECK(cudaDeviceSynchronize());
			timer.Stop();
			if (run > 0)
				time += timer.Elapsed();
		}
		time /= N_RUNS;

		// Copy the result C from the device
		CHECK(cudaMemcpy(C, d_C, sizeC, cudaMemcpyDeviceToHost));

		// Free device memories
		CHECK(cudaFree(d_A));
		CHECK(cudaFree(d_B));
		CHECK(cudaFree(d_C));

		printf("Grid size: %d * %d, block size: %d * %d\n",
				gridSize.x, gridSize.y, blockSize.x, blockSize.y);
	}

	double gflops = 2.0 * m * n * k / (time * 1e6);
	printf("Processing time (%s): %f ms  (%.1f GFLOP/s)\n",
			useDevice == true ? "use device" : "use host", time, gflops);
}

// Mean absolute difference between two arrays
float checkCorrectness(float *a1, float *a2, int size)
{
	double err = 0;
	for (int i = 0; i < size; i++)
		err += fabsf(a1[i] - a2[i]);
	return (float)(err / size);
}

void printDeviceInfo()
{
	cudaDeviceProp devProp;
	CHECK(cudaGetDeviceProperties(&devProp, 0));
	printf("**********GPU info**********\n");
	printf("Name: %s\n", devProp.name);
	printf("Compute capability: %d.%d\n", devProp.major, devProp.minor);
	printf("Num SMs: %d\n", devProp.multiProcessorCount);
	printf("Max num threads per SM: %d\n", devProp.maxThreadsPerMultiProcessor);
	printf("Max num warps per SM: %d\n", devProp.maxThreadsPerMultiProcessor / devProp.warpSize);
	printf("Shared memory per block: %zu bytes\n", devProp.sharedMemPerBlock);
	printf("GMEM: %zu bytes\n", devProp.totalGlobalMem);
	printf("****************************\n\n");
}

int main(int argc, char **argv)
{
	printDeviceInfo();

	int m = (1 << 10);   // rows of A and C
	int n = (1 << 9);    // columns of A = rows of B
	int k = (1 << 10);   // columns of B and C
	printf("A: %d x %d, B: %d x %d, C: %d x %d\n\n", m, n, n, k, m, k);

	// Set up input data
	float *h_A = (float *)malloc((size_t)m * n * sizeof(float));
	float *h_B = (float *)malloc((size_t)n * k * sizeof(float));
	float *h_C = (float *)malloc((size_t)m * k * sizeof(float));
	float *correct_C = (float *)malloc((size_t)m * k * sizeof(float));
	for (int i = 0; i < m * n; i++)
		h_A[i] = (float)rand() / (float)RAND_MAX;
	for (int i = 0; i < n * k; i++)
		h_B[i] = (float)rand() / (float)RAND_MAX;

	// Multiply on host (correct result)
	matrix_multiplication(h_A, h_B, correct_C, m, n, k);
	printf("\n");

	// Block size is fixed to TILE_WIDTH x TILE_WIDTH (the tiled kernel requires it)
	dim3 blockSize(TILE_WIDTH, TILE_WIDTH);

	printf("Basic Matrix Multiplication:\n");
	matrix_multiplication(h_A, h_B, h_C, m, n, k, true, blockSize, 1);
	printf("Error between device result and host result: %f\n\n", checkCorrectness(h_C, correct_C, m * k));

	printf("Shared memory (tiled) Matrix Multiplication:\n");
	matrix_multiplication(h_A, h_B, h_C, m, n, k, true, blockSize, 2);
	printf("Error between device result and host result: %f\n", checkCorrectness(h_C, correct_C, m * k));

	free(h_A);
	free(h_B);
	free(h_C);
	free(correct_C);
	return 0;
}
