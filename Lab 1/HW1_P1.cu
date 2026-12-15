#include <stdio.h>
#include <stdint.h>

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

void readPnm(char * fileName,
		int &numChannels, int &width, int &height, uint8_t * &pixels)
{
	FILE * f = fopen(fileName, "r");
	if (f == NULL)
	{
		printf("Cannot read %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	char type[3];
	fscanf(f, "%s", type);
	if (strcmp(type, "P2") == 0)
		numChannels = 1;
	else if (strcmp(type, "P3") == 0)
		numChannels = 3;
	else // In this exercise, we don't touch other types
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

	pixels = (uint8_t *)malloc(width * height * numChannels);
	for (int i = 0; i < width * height * numChannels; i++)
		fscanf(f, "%hhu", &pixels[i]);

	fclose(f);
}

void writePnm(uint8_t * pixels, int numChannels, int width, int height,
		char * fileName)
{
	FILE * f = fopen(fileName, "w");
	if (f == NULL)
	{
		printf("Cannot write %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	if (numChannels == 1)
		fprintf(f, "P2\n");
	else if (numChannels == 3)
		fprintf(f, "P3\n");
	else
	{
		fclose(f);
		printf("Cannot write %s\n", fileName);
		exit(EXIT_FAILURE);
	}

	fprintf(f, "%i\n%i\n255\n", width, height);

	for (int i = 0; i < width * height * numChannels; i++)
		fprintf(f, "%hhu\n", pixels[i]);

	fclose(f);
}

// Helper: clamp v into [lo, hi]. Usable on both host and device.
__host__ __device__ int clampInt(int v, int lo, int hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

#define NEAREST 0
#define BILINEAR 1

/*
Notation: the input image has size inWidth x inHeight, the output image has
size outWidth x outHeight. Both are RGB images stored as 1D arrays of uint8_t:
3 consecutive elements (red, green, blue) form one pixel, pixels are stored in
row-major order.

    scaleX = (float)inWidth / outWidth
    scaleY = (float)inHeight / outHeight

Output pixel (r, c) is mapped back to position (srcY, srcX) in the input image.

NEAREST:
    srcX = (int)((c + 0.5f) * scaleX), then clamp to [0, inWidth - 1]
    srcY = (int)((r + 0.5f) * scaleY), then clamp to [0, inHeight - 1]
    output pixel (r, c) = input pixel (srcY, srcX)

BILINEAR (for each channel):
    srcX = (c + 0.5f) * scaleX - 0.5f      srcY = (r + 0.5f) * scaleY - 0.5f
    x0 = (int)floorf(srcX)   y0 = (int)floorf(srcY)
    dx = srcX - x0           dy = srcY - y0       (computed BEFORE clamping)
    x1 = x0 + 1              y1 = y0 + 1
    clamp x0, x1 to [0, inWidth - 1] and y0, y1 to [0, inHeight - 1]
    p00 = in(y0, x0)   p01 = in(y0, x1)   p10 = in(y1, x0)   p11 = in(y1, x1)
    v = (1 - dy) * ((1 - dx) * p00 + dx * p01) + dy * ((1 - dx) * p10 + dx * p11)
    output value = (uint8_t)(v + 0.5f)
*/

__global__ void resizeNearestKernel(uint8_t * inPixels, int inWidth, int inHeight,
		uint8_t * outPixels, int outWidth, int outHeight)
{
	// TODO: Each thread computes one pixel of the OUTPUT image
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;

	if(c < outWidth && r < outHeight){
		float scaleX = inWidth * 1.0 / outWidth;
		float scaleY = inHeight * 1.0 / outHeight;

		int srcX = (int)((c + 0.5) * scaleX);
		int srcY = (int)((r + 0.5) * scaleY);

		if (srcX > inWidth - 1) srcX = inWidth - 1;
		if (srcY > inHeight - 1) srcY = inHeight - 1;
		int iIn = (srcY * inWidth + srcX) * 3;
		int iOut = (r * outWidth + c) * 3;

		outPixels[iOut]     = inPixels[iIn];
		outPixels[iOut + 1] = inPixels[iIn + 1];
		outPixels[iOut + 2] = inPixels[iIn + 2];
	}
}

__global__ void resizeBilinearKernel(uint8_t * inPixels, int inWidth, int inHeight,
		uint8_t * outPixels, int outWidth, int outHeight)
{
	// TODO: Each thread computes one pixel (all 3 channels) of the OUTPUT image
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;

	if(c < outWidth && r < outHeight){
		float scaleX = inWidth * 1.0 / outWidth;
		float scaleY = inHeight * 1.0 / outHeight;

		float srcX = (float)(c + 0.5f) * scaleX - 0.5f;
		float srcY = (float)(r + 0.5f) * scaleY - 0.5f;

		int x0 = floorf(srcX);
		int y0 = floorf(srcY);

		float dx = srcX - x0;
		float dy = srcY - y0;

		int x1 = x0 + 1;
		int y1 = y0 + 1;

		x0 = clampInt(x0, 0, inWidth - 1);
		x1 = clampInt(x1, 0, inWidth - 1);
		y0 = clampInt(y0, 0, inHeight - 1);
		y1 = clampInt(y1, 0, inHeight - 1);

		int iOut = (r * outWidth + c) * 3;

		for(int ch = 0; ch < 3; ch++){
			float p00 = inPixels[(y0 * inWidth + x0) * 3 + ch];
			float p01 = inPixels[(y0 * inWidth + x1) * 3 + ch];
			float p10 = inPixels[(y1 * inWidth + x0) * 3 + ch];
			float p11 = inPixels[(y1 * inWidth + x1) * 3 + ch];

			float v = (1.0f - dy) * ((1.0f - dx) * p00 + dx * p01) +
			          dy * ((1.0f - dx) * p10 + dx * p11);

			outPixels[iOut + ch] = (uint8_t)(v + 0.5f);
		}				
	}

}

void resizeImg(uint8_t * inPixels, int inWidth, int inHeight,
		uint8_t * outPixels, int outWidth, int outHeight,
		int method, bool useDevice=false, dim3 blockSize=dim3(1, 1))
{
	GpuTimer timer;
	timer.Start();
	if (useDevice == false)
	{
		float scaleX = (float)inWidth / outWidth;
		float scaleY = (float)inHeight / outHeight;
		if (method == NEAREST)
		{
			for (int r = 0; r < outHeight; r++)
			{
				for (int c = 0; c < outWidth; c++)
				{
					int srcX = (int)((c + 0.5f) * scaleX);
					int srcY = (int)((r + 0.5f) * scaleY);
					if (srcX > inWidth - 1) srcX = inWidth - 1;
					if (srcY > inHeight - 1) srcY = inHeight - 1;
					int iIn = (srcY * inWidth + srcX) * 3;
					int iOut = (r * outWidth + c) * 3;
					outPixels[iOut]     = inPixels[iIn];
					outPixels[iOut + 1] = inPixels[iIn + 1];
					outPixels[iOut + 2] = inPixels[iIn + 2];
				}
			}
		}
		else // BILINEAR
		{
			// TODO: Bilinear interpolation on host (see the formula above)
			for(int r = 0; r < outHeight; r++){
				for(int c = 0; c < outWidth; c++){
					float srcX = (float)(c + 0.5f) * scaleX - 0.5f;
					float srcY = (float)(r + 0.5f) * scaleY - 0.5f;

					int x0 = (int)floorf(srcX);
					int y0 = (int)floorf(srcY);

					float dx = srcX - x0;
					float dy = srcY - y0;

					int x1 = x0 + 1;
					int y1 = y0 + 1;

					x0 = clampInt(x0, 0, inWidth - 1);
					x1 = clampInt(x1, 0, inWidth - 1);
					y0 = clampInt(y0, 0, inHeight - 1);
					y1 = clampInt(y1, 0, inHeight - 1);

					int iOut = (r * outWidth + c) * 3;
					for(int ch = 0; ch < 3; ch++){
						float p00 = inPixels[(y0 * inWidth + x0) * 3 + ch];
						float p01 = inPixels[(y0 * inWidth + x1) * 3 + ch];
						float p10 = inPixels[(y1 * inWidth + x0) * 3 + ch];
						float p11 = inPixels[(y1 * inWidth + x1) * 3 + ch];

						float v = (1.0f - dy) * ((1.0f - dx) * p00 + dx * p01) +
								dy * ((1.0f - dx) * p10 + dx * p11);

						outPixels[iOut + ch] = (uint8_t)(v + 0.5f);
					}
				}
			}
		}
	}
	else // use device
	{
		cudaDeviceProp devProp;
		cudaGetDeviceProperties(&devProp, 0);
		printf("GPU name: %s\n", devProp.name);
		printf("GPU compute capability: %d.%d\n", devProp.major, devProp.minor);

		// TODO: Allocate device memories (note: input and output have DIFFERENT sizes)
		//Calculate size in bytes of input and output images
		size_t inBytes = inWidth * inHeight * 3 * sizeof(uint8_t);
		size_t outBytes = outWidth * outHeight * 3 * sizeof(uint8_t);

		//Allocate device memories
		uint8_t * d_inPixels, * d_outPixels;
		CHECK(cudaMalloc(&d_inPixels, inBytes));
		CHECK(cudaMalloc(&d_outPixels, outBytes));

		// TODO: Copy data to device memories
		CHECK(cudaMemcpy(d_inPixels, inPixels, inBytes, cudaMemcpyHostToDevice))

		// TODO: Set grid size and call the kernel that matches "method" (remember to check
		//       kernel error)
		dim3 gridSize((outWidth + blockSize.x - 1) / blockSize.x, (outHeight + blockSize.y - 1) / blockSize.y);
		if(method == NEAREST){
			//NEAREST
			resizeNearestKernel<<<gridSize, blockSize>>>(d_inPixels, inWidth, inHeight, d_outPixels, outWidth, outHeight);
		}else{
			//BILINEAR
			resizeBilinearKernel<<<gridSize, blockSize>>>(d_inPixels, inWidth, inHeight, d_outPixels, outWidth, outHeight);
		}
		CHECK(cudaGetLastError())
		CHECK(cudaDeviceSynchronize())
		// TODO: Copy result from device memories
		CHECK(cudaMemcpy(outPixels, d_outPixels, outBytes, cudaMemcpyDeviceToHost));

		// TODO: Free device memories
		CHECK(cudaFree(d_inPixels));
		CHECK(cudaFree(d_outPixels));
	}
	timer.Stop();
	float time = timer.Elapsed();
	printf("Processing time (%s, %s): %f ms\n\n",
			method == NEAREST ? "nearest" : "bilinear",
			useDevice == true ? "use device" : "use host", time);
}

float computeError(uint8_t * a1, uint8_t * a2, int n)
{
	float err = 0;
	for (int i = 0; i < n; i++)
		err += abs((int)a1[i] - (int)a2[i]);
	err /= n;
	return err;
}

char * concatStr(const char * s1, const char * s2)
{
	char * result = (char *)malloc(strlen(s1) + strlen(s2) + 1);
	strcpy(result, s1);
	strcat(result, s2);
	return result;
}

int main(int argc, char ** argv)
{
	// ./HW1_P1 in.pnm out.pnm newWidth newHeight [blockX blockY [bilinearTarget.pnm]]
	if (argc != 5 && argc != 7 && argc != 8)
	{
		printf("The number of arguments is invalid\n");
		return EXIT_FAILURE;
	}

	// Read input RGB image file
	int numChannels, inWidth, inHeight;
	uint8_t * inPixels;
	readPnm(argv[1], numChannels, inWidth, inHeight, inPixels);
	if (numChannels != 3)
		return EXIT_FAILURE; // Input image must be RGB
	int outWidth = atoi(argv[3]);
	int outHeight = atoi(argv[4]);
	if (outWidth <= 0 || outHeight <= 0)
	{
		printf("The output size is invalid\n");
		return EXIT_FAILURE;
	}
	printf("Input size (width x height): %i x %i\n", inWidth, inHeight);
	printf("Output size (width x height): %i x %i\n\n", outWidth, outHeight);

	dim3 blockSize(32, 32); // Default
	if (argc >= 7)
	{
		blockSize.x = atoi(argv[5]);
		blockSize.y = atoi(argv[6]);
	}
	int nOut = outWidth * outHeight * 3;

	// Initialize CUDA once before timing, so that the first measured device run
	// does not include the CUDA initialization time
	CHECK(cudaFree(0));

	// Nearest neighbor: host vs device
	printf("===== Nearest neighbor =====\n");
	uint8_t * nearestHost = (uint8_t *)malloc(nOut);
	uint8_t * nearestDevice = (uint8_t *)malloc(nOut);
	resizeImg(inPixels, inWidth, inHeight, nearestHost, outWidth, outHeight, NEAREST);
	resizeImg(inPixels, inWidth, inHeight, nearestDevice, outWidth, outHeight, NEAREST,
			true, blockSize);
	printf("Error between device result and host result: %f\n\n",
			computeError(nearestDevice, nearestHost, nOut));

	// Bilinear: host vs (optional) target, device vs host
	printf("===== Bilinear =====\n");
	uint8_t * bilinearHost = (uint8_t *)malloc(nOut);
	uint8_t * bilinearDevice = (uint8_t *)malloc(nOut);
	resizeImg(inPixels, inWidth, inHeight, bilinearHost, outWidth, outHeight, BILINEAR);
	if (argc == 8)
	{
		int tChannels, tWidth, tHeight;
		uint8_t * targetPixels;
		readPnm(argv[7], tChannels, tWidth, tHeight, targetPixels);
		if (tChannels != 3 || tWidth != outWidth || tHeight != outHeight)
			printf("The shape of the target image does not match the output size\n\n");
		else
			printf("Error between host result and target: %f\n\n",
					computeError(bilinearHost, targetPixels, nOut));
		free(targetPixels);
	}
	resizeImg(inPixels, inWidth, inHeight, bilinearDevice, outWidth, outHeight, BILINEAR,
			true, blockSize);
	printf("Error between device result and host result: %f\n",
			computeError(bilinearDevice, bilinearHost, nOut));

	// Write results to files
	char * outFileNameBase = strtok(argv[2], "."); // Get rid of extension
	writePnm(nearestHost, 3, outWidth, outHeight, concatStr(outFileNameBase, "_nearest_host.pnm"));
	writePnm(nearestDevice, 3, outWidth, outHeight, concatStr(outFileNameBase, "_nearest_device.pnm"));
	writePnm(bilinearHost, 3, outWidth, outHeight, concatStr(outFileNameBase, "_bilinear_host.pnm"));
	writePnm(bilinearDevice, 3, outWidth, outHeight, concatStr(outFileNameBase, "_bilinear_device.pnm"));

	// Free memories
	free(inPixels);
	free(nearestHost);
	free(nearestDevice);
	free(bilinearHost);
	free(bilinearDevice);
}
