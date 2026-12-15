#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_FILTER_WIDTH 31
__constant__ float dc_filter[MAX_FILTER_WIDTH * MAX_FILTER_WIDTH];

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

void readPnm(char * fileName, int &width, int &height, uchar3 * &pixels)
{
	FILE * f = fopen(fileName, "r");
	if (f == NULL)
	{
		printf("Cannot read %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	char type[3];
	fscanf(f, "%2s", type);

	if (strcmp(type, "P3") != 0) // In this exercise, we don't touch other types
	{
		fclose(f);
		printf("Cannot read %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	fscanf(f, "%i", &width);
	fscanf(f, "%i", &height);

	int max_val;
	fscanf(f, "%i", &max_val);
	if (max_val > 255) // In this exercise, we assume 1 byte per value
	{
		fclose(f);
		printf("Cannot read %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	pixels = (uchar3 *)malloc(width * height * sizeof(uchar3));
	for (int i = 0; i < width * height; i++)
		fscanf(f, "%hhu%hhu%hhu", &pixels[i].x, &pixels[i].y, &pixels[i].z);

	fclose(f);
}

void writePnm(uchar3 * pixels, int width, int height, char * fileName)
{
	FILE * f = fopen(fileName, "w");
	if (f == NULL)
	{
		printf("Cannot write %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	fprintf(f, "P3\n%i\n%i\n255\n", width, height);

	for (int i = 0; i < width * height; i++)
		fprintf(f, "%hhu\n%hhu\n%hhu\n", pixels[i].x, pixels[i].y, pixels[i].z);

	fclose(f);
}

// Clamp v to [lo, hi] (used for border handling, on both host and device)
__host__ __device__ inline int clampInt(int v, int lo, int hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

// Convert a non-negative float to uint8_t with rounding (on both host and device)
__host__ __device__ inline unsigned char toUchar(float v)
{
	v += 0.5f;
	return v >= 255.0f ? 255 : (unsigned char)v;
}

// Kernel 1: naive convolution, every thread reads its neighbors from GMEM
__global__ void convKernel1(uchar3 * inPixels, int width, int height,
		float * filter, int filterWidth,
		uchar3 * outPixels)
{
	// TODO
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;
	if(c < width && r < height){
		int half = filterWidth / 2;
		float sumR = 0, sumG = 0, sumB = 0;
		for (int fr = 0; fr < filterWidth; fr++){
			int inR = clampInt(r + fr - half, 0, height - 1);
			for (int fc = 0; fc < filterWidth; fc++){
				int inC = clampInt(c + fc - half, 0, width - 1);
				uchar3 p = inPixels[inR * width + inC];
				float f = filter[fr * filterWidth + fc];
				sumR += f * p.x;
				sumG += f * p.y;
				sumB += f * p.z;
			}
		}
		outPixels[r * width + c] = make_uchar3(toUchar(sumR), toUchar(sumG), toUchar(sumB));
	}
}
//Helper function: Load pixel from global memory into shared memory
template <typename T>
__device__ inline void loadTileToSmem(const T * inPixels, T * s_tile, int width, int height, int half){
	//Lý do của việc cộng thêm 2 * half là vì, trong cùng 1 block, có thể phải cần thêm pixel nằm ngoài vùng cần tính
	int tileW = (int)blockDim.x + 2 * half; 
	int tileH = (int)blockDim.y + 2 * half; 
	int tileSize = tileW * tileH;
	int tileStartC = (int)(blockIdx.x * blockDim.x) - half;
	int tileStartR = (int)(blockIdx.y * blockDim.y) - half;

	int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x); //Ví trị hiện tại của thread (suy ra 1 chiều)
	int numThreads = (int)(blockDim.x * blockDim.y);
	for (int idx = tid; idx < tileSize; idx += numThreads){
		int tr = idx / tileW; 
		int tc = idx % tileW;
		int inR = clampInt(tileStartR + tr, 0, height - 1);
		int inC = clampInt(tileStartC + tc, 0, width - 1);
		s_tile[idx] = inPixels[inR * width + inC]; 
	}
}
// Kernel 2: each block loads its input tile (block + halo) into SMEM once,
// then all threads of the block reuse it
__global__ void convKernel2(uchar3 * inPixels, int width, int height,
		float * filter, int filterWidth,
		uchar3 * outPixels)
{
	extern __shared__ uchar3 s_inPixels[];
	// TODO
	int half = filterWidth / 2;
	//Load from global into shared memory
	loadTileToSmem(inPixels, s_inPixels, width, height, half); 
	__syncthreads(); 
	int c = blockIdx.x * blockDim.x + threadIdx.x; 
	int r = blockIdx.y * blockDim.y + threadIdx.y; 
	int tileW = blockDim.x + 2 * half;
	if(c < width && r < height){
		float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
		for (int fr = 0; fr < filterWidth; fr++){
			for (int fc = 0; fc < filterWidth; fc++){
				int sr = threadIdx.y + fr;
				int sc = threadIdx.x + fc;   
				uchar3 p = s_inPixels[sr * tileW + sc];
				float f = filter[fr * filterWidth + fc];
				sumR += f * p.x;
				sumG += f * p.y;
				sumB += f * p.z;
			}
		}
		outPixels[r * width + c] = make_uchar3(toUchar(sumR), toUchar(sumG), toUchar(sumB));
	}
}

// Kernel 3: same as kernel 2, but the filter is read from CMEM (dc_filter)
__global__ void convKernel3(uchar3 * inPixels, int width, int height,
		int filterWidth,
		uchar3 * outPixels)
{
	extern __shared__ uchar3 s_inPixels[];
	// TODO
	int half = filterWidth / 2;
	loadTileToSmem(inPixels, s_inPixels, width, height, half); 
	__syncthreads(); 
	int c = blockIdx.x * blockDim.x + threadIdx.x; 
	int r = blockIdx.y * blockDim.y + threadIdx.y; 
	int tileW = blockDim.x + 2 * half;
	if(c < width && r < height){
		float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
		for (int fr = 0; fr < filterWidth; fr++){
			for (int fc = 0; fc < filterWidth; fc++){
				int sr = threadIdx.y + fr;
				int sc = threadIdx.x + fc;   
				uchar3 p = s_inPixels[sr * tileW + sc];
				float f = dc_filter[fr * filterWidth + fc];
				sumR += f * p.x;
				sumG += f * p.y;
				sumB += f * p.z;
			}
		}
		outPixels[r * width + c] = make_uchar3(toUchar(sumR), toUchar(sumG), toUchar(sumB));
	}


}

// Kernel 4: same as kernel 3, but pixels are stored as uchar4 (4 bytes, aligned):
// one 4-byte load per pixel instead of three 1-byte loads. The 4th byte (w) is padding.
__global__ void convKernel4(uchar4 * inPixels, int width, int height,
		int filterWidth,
		uchar4 * outPixels)
{
	extern __shared__ uchar4 s_inPixels4[];
	// TODO
	int half = filterWidth / 2;
	int tileW = blockDim.x + 2 * half;
	loadTileToSmem(inPixels, s_inPixels4, width, height, half);
	__syncthreads();

	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;
	if(r < height && c < width){
		float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
		for (int fr = 0; fr < filterWidth; fr++){
			for (int fc = 0; fc < filterWidth; fc++){
				int sr = threadIdx.y + fr;
				int sc = threadIdx.x + fc;
				uchar4 p = s_inPixels4[sr * tileW + sc];
				float f = dc_filter[fr * filterWidth + fc];
				sumR += f * p.x;
				sumG += f * p.y;
				sumB += f * p.z;
			}
		}
		outPixels[r * width + c] = make_uchar4(toUchar(sumR), toUchar(sumG), toUchar(sumB), 0);
	}
}

void convImg(uchar3 * inPixels, int width, int height, float * filter, int filterWidth,
		uchar3 * outPixels,
		bool useDevice=false, dim3 blockSize=dim3(1, 1), int kernelType=1)
{
	GpuTimer timer;
	if (useDevice == false)
	{
		printf("\nHost, ");
		timer.Start();
		int half = filterWidth / 2;
		for (int r = 0; r < height; r++)
		{
			for (int c = 0; c < width; c++)
			{
				float sumR = 0, sumG = 0, sumB = 0;
				for (int fr = 0; fr < filterWidth; fr++)
				{
					int inR = clampInt(r + fr - half, 0, height - 1);
					for (int fc = 0; fc < filterWidth; fc++)
					{
						int inC = clampInt(c + fc - half, 0, width - 1);
						uchar3 p = inPixels[inR * width + inC];
						float f = filter[fr * filterWidth + fc];
						sumR += f * p.x;
						sumG += f * p.y;
						sumB += f * p.z;
					}
				}
				outPixels[r * width + c] = make_uchar3(toUchar(sumR), toUchar(sumG), toUchar(sumB));
			}
		}
		timer.Stop();
		printf("processing time: %f ms\n", timer.Elapsed());
		return;
	}

	// Use device
	printf("\nKernel %i, ", kernelType);
	int nPixels = width * height;
	size_t filterSize = filterWidth * filterWidth * sizeof(float);
	dim3 gridSize((width - 1) / blockSize.x + 1, (height - 1) / blockSize.y + 1);
	printf("block size %ix%i, grid size %ix%i\n", blockSize.x, blockSize.y, gridSize.x, gridSize.y);

	if (kernelType == 4)
	{
		// Convert uchar3 -> uchar4 on the host (not counted in the kernel time)
		uchar4 * inPixels4 = (uchar4 *)malloc(nPixels * sizeof(uchar4));
		uchar4 * outPixels4 = (uchar4 *)malloc(nPixels * sizeof(uchar4));
		for (int i = 0; i < nPixels; i++)
			inPixels4[i] = make_uchar4(inPixels[i].x, inPixels[i].y, inPixels[i].z, 0);

		uchar4 * d_inPixels4, * d_outPixels4;
		CHECK(cudaMalloc(&d_inPixels4, nPixels * sizeof(uchar4)));
		CHECK(cudaMalloc(&d_outPixels4, nPixels * sizeof(uchar4)));
		CHECK(cudaMemcpy(d_inPixels4, inPixels4, nPixels * sizeof(uchar4), cudaMemcpyHostToDevice));
		CHECK(cudaMemcpyToSymbol(dc_filter, filter, filterSize));

		timer.Start();
		// TODO: call convKernel4 (remember the 3rd parameter: SMEM size in bytes)
		int half = filterWidth / 2;
		size_t smemSize = (size_t)(blockSize.x + 2 * half) * (blockSize.y + 2 * half) * sizeof(uchar4);
		convKernel4<<<gridSize, blockSize, smemSize>>>(d_inPixels4, width, height, filterWidth, d_outPixels4);
		timer.Stop();
		float time = timer.Elapsed();
		CHECK(cudaGetLastError());
		CHECK(cudaDeviceSynchronize());
		printf("Kernel time: %f ms\n", time);

		CHECK(cudaMemcpy(outPixels4, d_outPixels4, nPixels * sizeof(uchar4), cudaMemcpyDeviceToHost));
		for (int i = 0; i < nPixels; i++)
			outPixels[i] = make_uchar3(outPixels4[i].x, outPixels4[i].y, outPixels4[i].z);

		CHECK(cudaFree(d_inPixels4));
		CHECK(cudaFree(d_outPixels4));
		free(inPixels4);
		free(outPixels4);
		return;
	}

	// Kernels 1, 2, 3: Allocate device memories
	uchar3 * d_inPixels, * d_outPixels;
	float * d_filter;
	size_t pixelsSize = nPixels * sizeof(uchar3);
	CHECK(cudaMalloc(&d_inPixels, pixelsSize));
	CHECK(cudaMalloc(&d_outPixels, pixelsSize));
	if (kernelType == 1 || kernelType == 2)
	{
		CHECK(cudaMalloc(&d_filter, filterSize));
	}

	// Copy data to device memories
	CHECK(cudaMemcpy(d_inPixels, inPixels, pixelsSize, cudaMemcpyHostToDevice));
	if (kernelType == 1 || kernelType == 2)
	{
		CHECK(cudaMemcpy(d_filter, filter, filterSize, cudaMemcpyHostToDevice));
	}
	else
	{
		// TODO: copy data from "filter" (on host) to "dc_filter" (on CMEM of device)
		CHECK(cudaMemcpyToSymbol(dc_filter, filter, filterSize));
	}

	// Call kernel
	timer.Start();
	if (kernelType == 1)
	{
		// TODO: call convKernel1
		convKernel1<<<gridSize, blockSize>>>(d_inPixels, width, height, d_filter, filterWidth, d_outPixels);

	}
	else if (kernelType == 2)
	{
		// TODO: call convKernel2 (remember the 3rd parameter: SMEM size in bytes)
		int half = filterWidth / 2;
		size_t smemSize = (size_t)(blockSize.x + 2 * half) * (blockSize.y + 2 * half) * sizeof(uchar3);
		convKernel2<<<gridSize, blockSize, smemSize>>>(d_inPixels, width, height, d_filter, filterWidth, d_outPixels);

	}
	else
	{
		// TODO: call convKernel3 (remember the 3rd parameter: SMEM size in bytes)
		int half = filterWidth / 2;
		size_t smemSize = (size_t)(blockSize.x + 2 * half) * (blockSize.y + 2 * half) * sizeof(uchar3);
		convKernel3<<<gridSize, blockSize, smemSize>>>(d_inPixels, width, height, filterWidth, d_outPixels);

	}
	timer.Stop();
	float time = timer.Elapsed();
	CHECK(cudaGetLastError());
	CHECK(cudaDeviceSynchronize());
	printf("Kernel time: %f ms\n", time);

	// Copy result from device memory
	CHECK(cudaMemcpy(outPixels, d_outPixels, pixelsSize, cudaMemcpyDeviceToHost));

	// Free device memories
	CHECK(cudaFree(d_inPixels));
	CHECK(cudaFree(d_outPixels));
	if (kernelType == 1 || kernelType == 2)
	{
		CHECK(cudaFree(d_filter));
	}
}

float computeError(uchar3 * a1, uchar3 * a2, int n)
{
	float err = 0;
	for (int i = 0; i < n; i++)
	{
		err += abs((int)a1[i].x - (int)a2[i].x);
		err += abs((int)a1[i].y - (int)a2[i].y);
		err += abs((int)a1[i].z - (int)a2[i].z);
	}
	err /= (n * 3);
	return err;
}

void printError(uchar3 * deviceResult, uchar3 * hostResult, int width, int height)
{
	float err = computeError(deviceResult, hostResult, width * height);
	printf("Error: %f\n", err);
}

char * concatStr(const char * s1, const char * s2)
{
	char * result = (char *)malloc(strlen(s1) + strlen(s2) + 1);
	strcpy(result, s1);
	strcat(result, s2);
	return result;
}

void printDeviceInfo()
{
	cudaDeviceProp devProv;
	CHECK(cudaGetDeviceProperties(&devProv, 0));
	printf("**********GPU info**********\n");
	printf("Name: %s\n", devProv.name);
	printf("Compute capability: %d.%d\n", devProv.major, devProv.minor);
	printf("Num SMs: %d\n", devProv.multiProcessorCount);
	printf("Max num threads per SM: %d\n", devProv.maxThreadsPerMultiProcessor);
	printf("Max num warps per SM: %d\n", devProv.maxThreadsPerMultiProcessor / devProv.warpSize);
	printf("GMEM: %lu bytes\n", devProv.totalGlobalMem);
	printf("CMEM: %lu bytes\n", devProv.totalConstMem);
	printf("L2 cache: %i bytes\n", devProv.l2CacheSize);
	printf("SMEM / one SM: %lu bytes\n", devProv.sharedMemPerMultiprocessor);
	printf("SMEM / one block: %lu bytes\n", devProv.sharedMemPerBlock);
	printf("****************************\n");
}

int main(int argc, char ** argv)
{
	if (argc != 4 && argc != 6)
	{
		printf("Usage: %s in.pnm out.pnm filterWidth [blockX blockY]\n", argv[0]);
		return EXIT_FAILURE;
	}

	printDeviceInfo();

	// Read input image file
	int width, height;
	uchar3 * inPixels;
	readPnm(argv[1], width, height, inPixels);
	printf("\nImage size (width x height): %i x %i\n", width, height);

	// Set up a Gaussian blur filter (normalized: the weights sum to 1)
	int filterWidth = atoi(argv[3]);
	if (filterWidth < 1 || filterWidth > MAX_FILTER_WIDTH || filterWidth % 2 == 0)
	{
		printf("filterWidth must be odd and in [1, %i]\n", MAX_FILTER_WIDTH);
		return EXIT_FAILURE;
	}
	float * filter = (float *)malloc(filterWidth * filterWidth * sizeof(float));
	float sigma = filterWidth / 6.0f;
	int half = filterWidth / 2;
	float sum = 0;
	for (int filterR = 0; filterR < filterWidth; filterR++)
	{
		for (int filterC = 0; filterC < filterWidth; filterC++)
		{
			float dy = filterR - half, dx = filterC - half;
			float w = expf(-(dx * dx + dy * dy) / (2 * sigma * sigma));
			filter[filterR * filterWidth + filterC] = w;
			sum += w;
		}
	}
	for (int i = 0; i < filterWidth * filterWidth; i++)
		filter[i] /= sum;
	printf("Filter: Gaussian %ix%i, sigma = %.3f\n", filterWidth, filterWidth, sigma);

	// Convolution on host (correct result)
	uchar3 * correctOutPixels = (uchar3 *)malloc(width * height * sizeof(uchar3));
	convImg(inPixels, width, height, filter, filterWidth, correctOutPixels);

	// Convolution on device with 4 kernels
	dim3 blockSize(32, 8); // Default
	if (argc == 6)
	{
		blockSize.x = atoi(argv[4]);
		blockSize.y = atoi(argv[5]);
	}
	uchar3 * outPixels[4];
	for (int k = 1; k <= 4; k++)
	{
		outPixels[k - 1] = (uchar3 *)malloc(width * height * sizeof(uchar3));
		convImg(inPixels, width, height, filter, filterWidth, outPixels[k - 1], true, blockSize, k);
		printError(outPixels[k - 1], correctOutPixels, width, height);
	}

	// Write results to files
	char * outFileNameBase = argv[2];
	char * dot = strrchr(outFileNameBase, '.');
	if (dot != NULL && strchr(dot, '/') == NULL)
		*dot = '\0'; // Get rid of extension
	writePnm(correctOutPixels, width, height, concatStr(outFileNameBase, "_host.pnm"));
	writePnm(outPixels[0], width, height, concatStr(outFileNameBase, "_device1.pnm"));
	writePnm(outPixels[1], width, height, concatStr(outFileNameBase, "_device2.pnm"));
	writePnm(outPixels[2], width, height, concatStr(outFileNameBase, "_device3.pnm"));
	writePnm(outPixels[3], width, height, concatStr(outFileNameBase, "_device4.pnm"));

	// Free memories
	free(inPixels);
	free(filter);
	free(correctOutPixels);
	for (int k = 0; k < 4; k++)
		free(outPixels[k]);
	return 0;
}
