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

/*
Edge detection with the Sobel operator, in 2 steps:

Step 1 - convert the RGB image to grayscale (same as the lecture):
    gray = 0.299f*red + 0.587f*green + 0.114f*blue, stored as uint8_t
    (the conversion float -> uint8_t simply drops the fractional part)

Step 2 - apply 2 filters of size filterWidth x filterWidth (= 3 x 3) on the gray image:
    filterX (horizontal changes)    filterY (vertical changes)
        -1  0  1                        -1 -2 -1
        -2  0  2                         0  0  0
        -1  0  1                         1  2  1
    Gx(r, c) = sum over (fr, fc) of filterX[fr][fc] * gray(r + fr - filterWidth/2, c + fc - filterWidth/2)
    Gy(r, c) = same with filterY
    Border: if a row (column) index is < 0, use 0; if it is > height - 1 (width - 1),
            use height - 1 (width - 1)  -> same rule as the blur exercise
    out(r, c) = (uint8_t)fminf(sqrtf(Gx*Gx + Gy*Gy), 255.0f)
*/

// Helper: clamp v into [lo, hi]. Usable on both host and device.
__host__ __device__ int clampInt(int v, int lo, int hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

// Version 1 - kernel 1/2: RGB -> gray
__global__ void convertRgb2GrayKernel(uchar3 * inPixels, int width, int height,
		uint8_t * grayPixels)
{
	// TODO: Each thread converts one pixel
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;

	if(c < width && r < height){
		int idx = r * width + c;
		grayPixels[idx] = (uint8_t)(0.299f * inPixels[idx].x + 0.587f * inPixels[idx].y + 0.114f * inPixels[idx].z);
	}
}

// Version 1 - kernel 2/2: Sobel on the gray image
__global__ void sobelKernel(uint8_t * grayPixels, int width, int height,
		float * filterX, float * filterY, int filterWidth,
		uint8_t * outPixels)
{
	// TODO: Each thread computes one output pixel
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;

	if(c < width && r < height){
		int halfFilter = filterWidth / 2;

		float Gx = 0.0f;
		float Gy = 0.0f;
		for(int fr = -halfFilter; fr <= halfFilter; fr++){
			for(int fc = -halfFilter; fc <= halfFilter; fc++){
				int inR = r + fr;
				int inC = c + fc;
				if(inR < 0) inR = 0;
				if(inR >= height) inR = height - 1;
				if(inC < 0) inC = 0;
				if(inC >= width) inC = width - 1;
				int idx = inR * width + inC;
				Gx += filterX[(fr + halfFilter) * filterWidth + (fc + halfFilter)] * grayPixels[idx];
				Gy += filterY[(fr + halfFilter) * filterWidth + (fc + halfFilter)] * grayPixels[idx];
			}
		}
		outPixels[r * width + c] = (uint8_t)fminf(sqrtf(Gx * Gx + Gy * Gy), 255.0f);
	}
	
}

// Version 2: one fused kernel (RGB -> gray computed on the fly + Sobel)
__global__ void sobelFusedKernel(uchar3 * inPixels, int width, int height,
		float * filterX, float * filterY, int filterWidth,
		uint8_t * outPixels)
{
	// TODO: Each thread computes one output pixel; compute the gray value of each
	//       neighbor directly from inPixels (convert to uint8_t exactly as in step 1!)
	
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;

	if(c < width && r < height){
		int halfFilter = filterWidth / 2;
		float Gx = 0.0f;
		float Gy = 0.0f;
		
		for(int fr = -halfFilter; fr <= halfFilter; fr++){
			for(int fc = -halfFilter; fc <= halfFilter; fc++){
				int inR = clampInt(r + fr, 0, height - 1);
				int inC = clampInt(c + fc, 0, width - 1);

				int idx = inR * width + inC;

				uint8_t gray = (uint8_t)(0.299f * inPixels[idx].x + 0.587f * inPixels[idx].y + 0.114f * inPixels[idx].z);
				Gx += filterX[(fr + halfFilter) * filterWidth + (fc + halfFilter)] * gray;
				Gy += filterY[(fr + halfFilter) * filterWidth + (fc + halfFilter)] * gray;
			}
		}
		outPixels[r * width + c] = (uint8_t)fminf(sqrtf(Gx * Gx + Gy * Gy), 255.0f);
	}
}

void detectEdges(uchar3 * inPixels, int width, int height,
		float * filterX, float * filterY, int filterWidth,
		uint8_t * outPixels,
		bool useDevice=false, dim3 blockSize=dim3(1, 1), int version=1)
{
	GpuTimer timer;
	timer.Start();
	if (useDevice == false)
	{
		// TODO: Step 1 (RGB -> gray) then step 2 (Sobel), sequentially
		//Convert RGV into Gray scale
		//gray = 0.299f*red + 0.587f*green + 0.114f*blue, stored as uint8_t
		uint8_t *grayPixels = (uint8_t *)malloc(width * height);
		for(int r = 0; r < height; r++){
			for(int c = 0; c < width; c++){
				int iOut = r * width + c;
				grayPixels[iOut] = (uint8_t)(0.299f * inPixels[iOut].x + 0.587f * inPixels[iOut].y + 0.114f * inPixels[iOut].z);
			}
		}
		//Sobel
		int halfFilter = filterWidth / 2;
		for(int r = 0; r < height; r++){
			for(int c = 0; c < width; c++){
				float Gx = 0.0f;
				float Gy = 0.0f;
				for(int fr = -halfFilter; fr <= halfFilter; fr++){
					for(int fc = -halfFilter; fc <= halfFilter; fc++){
						int inR = clampInt(r + fr, 0, height - 1);
						int inC = clampInt(c + fc, 0, width - 1);
						int idx = inR * width + inC;
						Gx += filterX[(fr + halfFilter) * filterWidth + (fc + halfFilter)] * grayPixels[idx];
						Gy += filterY[(fr + halfFilter) * filterWidth + (fc + halfFilter)] * grayPixels[idx];
					}
				}
				outPixels[r * width + c] = (uint8_t)fminf(sqrtf(Gx * Gx + Gy * Gy), 255.0f);
			}
		}
		free(grayPixels);
	}
	else // Use device
	{
		cudaDeviceProp devProp;
		cudaGetDeviceProperties(&devProp, 0);
		printf("GPU name: %s\n", devProp.name);
		printf("GPU compute capability: %d.%d\n", devProp.major, devProp.minor);

		// TODO: Allocate device memories (input, output, 2 filters; version 1 also needs a
		//       gray image) and copy data to device memories
		uchar3 *d_inPixels;
		uint8_t *d_outPixels;
		float* d_filterX, *d_filterY;
		uint8_t* d_grayPixels;

		//Calculate byte
		size_t inBytes = (size_t)(width * height) * sizeof(uchar3);
		size_t outBytes = (size_t)(width * height) * sizeof(uint8_t);
		size_t filterBytes = filterWidth * filterWidth * sizeof(float);
		
		CHECK(cudaMalloc(&d_inPixels, inBytes))
		CHECK(cudaMalloc(&d_outPixels, outBytes));
		CHECK(cudaMalloc(&d_filterX, filterBytes));
		CHECK(cudaMalloc(&d_filterY, filterBytes));

		//Copy data from host to device
		CHECK(cudaMemcpy(d_inPixels, inPixels, inBytes, cudaMemcpyHostToDevice))
		CHECK(cudaMemcpy(d_filterX, filterX, filterBytes, cudaMemcpyHostToDevice))
		CHECK(cudaMemcpy(d_filterY, filterY, filterBytes, cudaMemcpyHostToDevice))
		if(version == 1)
		{
			CHECK(cudaMalloc(&d_grayPixels, outBytes));
		}

		GpuTimer kernelTimer;
		kernelTimer.Start();
		// TODO: Set grid size and call the kernel(s), remember to check kernel errors.
		//       Version 1: convertRgb2GrayKernel then sobelKernel (the gray image stays on the
		//       device). Version 2: sobelFusedKernel

		//Calculate gridsize
		dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

		if(version == 1){
			convertRgb2GrayKernel<<<gridSize, blockSize>>>(d_inPixels, width, height, d_grayPixels);	
			CHECK(cudaGetLastError());
			CHECK(cudaDeviceSynchronize());
			sobelKernel<<<gridSize, blockSize>>>(d_grayPixels, width, height, d_filterX, d_filterY, filterWidth, d_outPixels);
			CHECK(cudaGetLastError());
			CHECK(cudaDeviceSynchronize());
		}else{
			sobelFusedKernel<<<gridSize, blockSize>>>(d_inPixels, width, height, d_filterX, d_filterY, filterWidth, d_outPixels);
			CHECK(cudaGetLastError());
			CHECK(cudaDeviceSynchronize());
		}
		kernelTimer.Stop();
		printf("Kernel time (version %d): %f ms\n", version, kernelTimer.Elapsed());

		// TODO: Copy result from device memories and free device memories
		CHECK(cudaMemcpy(outPixels, d_outPixels, outBytes, cudaMemcpyDeviceToHost))

		//FREE MEM
		CHECK(cudaFree(d_inPixels));
		CHECK(cudaFree(d_outPixels));
		CHECK(cudaFree(d_filterX));
		CHECK(cudaFree(d_filterY));
		if (version == 1)
		{
			CHECK(cudaFree(d_grayPixels));
		}
	}
	timer.Stop();
	float time = timer.Elapsed();
	if (useDevice)
		printf("Total time (use device, version %d): %f ms\n", version, time);
	else
		printf("Total time (use host): %f ms\n", time);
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
	// ./HW1_P2 in.pnm out.pnm target.pnm [blockX blockY]   (target.pnm can be "-")
	if (argc != 4 && argc != 6)
	{
		printf("The number of arguments is invalid\n");
		return EXIT_FAILURE;
	}

	// Read input RGB image file
	int numChannels, width, height;
	uint8_t * inBytes;
	readPnm(argv[1], numChannels, width, height, inBytes);
	if (numChannels != 3)
		return EXIT_FAILURE; // Input image must be RGB
	uchar3 * inPixels = (uchar3 *)inBytes; // 3 consecutive bytes = 1 uchar3 (x = red, y = green, z = blue)
	printf("Image size (width x height): %i x %i\n\n", width, height);

	// Read correct (target) output image file: a grayscale image
	// Pass "-" instead of a file name if you don't have a target (e.g. your own test images)
	bool hasTarget = strcmp(argv[3], "-") != 0;
	uint8_t * targetPixels = NULL;
	if (hasTarget)
	{
		int targetChannels, targetWidth, targetHeight;
		readPnm(argv[3], targetChannels, targetWidth, targetHeight, targetPixels);
		if (targetChannels != 1 || targetWidth != width || targetHeight != height)
		{
			printf("The shape of the target image is invalid\n");
			return EXIT_FAILURE;
		}
	}

	// Set up the Sobel filters
	int filterWidth = 3;
	float filterX[9] = {-1, 0, 1,
	                    -2, 0, 2,
	                    -1, 0, 1};
	float filterY[9] = {-1, -2, -1,
	                     0,  0,  0,
	                     1,  2,  1};

	dim3 blockSize(32, 32); // Default
	if (argc == 6)
	{
		blockSize.x = atoi(argv[4]);
		blockSize.y = atoi(argv[5]);
	}
	int n = width * height;

	// Initialize CUDA once before timing, so that the first measured device run
	// does not include the CUDA initialization time
	CHECK(cudaFree(0));

	// Host
	uint8_t * hostOutPixels = (uint8_t *)malloc(n);
	detectEdges(inPixels, width, height, filterX, filterY, filterWidth, hostOutPixels);
	if (hasTarget)
		printf("Error (host vs target): %f\n", computeError(hostOutPixels, targetPixels, n));
	printf("\n");

	// Device, version 1 (2 kernels)
	uint8_t * device1OutPixels = (uint8_t *)malloc(n);
	detectEdges(inPixels, width, height, filterX, filterY, filterWidth, device1OutPixels,
			true, blockSize, 1);
	if (hasTarget)
		printf("Error (device version 1 vs target): %f\n", computeError(device1OutPixels, targetPixels, n));
	else
		printf("Error (device version 1 vs host): %f\n", computeError(device1OutPixels, hostOutPixels, n));
	printf("\n");

	// Device, version 2 (1 fused kernel)
	uint8_t * device2OutPixels = (uint8_t *)malloc(n);
	detectEdges(inPixels, width, height, filterX, filterY, filterWidth, device2OutPixels,
			true, blockSize, 2);
	if (hasTarget)
		printf("Error (device version 2 vs target): %f\n", computeError(device2OutPixels, targetPixels, n));
	else
		printf("Error (device version 2 vs host): %f\n", computeError(device2OutPixels, hostOutPixels, n));

	// Write results to files
	char * outFileNameBase = strtok(argv[2], "."); // Get rid of extension
	writePnm(hostOutPixels, 1, width, height, concatStr(outFileNameBase, "_host.pnm"));
	writePnm(device1OutPixels, 1, width, height, concatStr(outFileNameBase, "_device1.pnm"));
	writePnm(device2OutPixels, 1, width, height, concatStr(outFileNameBase, "_device2.pnm"));

	// Free memories
	free(inBytes);
	if (targetPixels != NULL)
		free(targetPixels);
	free(hostOutPixels);
	free(device1OutPixels);
	free(device2OutPixels);
}
