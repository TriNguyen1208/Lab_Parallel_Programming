#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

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

// ========================================
// Reading / writing binary PNM (P6) frames
// ========================================
// Returns false if the file does not exist
bool readFrame(const char * fileName, int &width, int &height, uchar3 * &pixels)
{
	FILE * f = fopen(fileName, "rb");
	if (f == NULL)
		return false;

	char type[3];
	int max_val;
	if (fscanf(f, "%2s %i %i %i", type, &width, &height, &max_val) != 4 ||
			strcmp(type, "P6") != 0 || max_val > 255)
	{
		printf("Cannot read %s (expected a binary P6 file)\n", fileName);
		exit(EXIT_FAILURE);
	}
	fgetc(f); // the single whitespace after max_val

	pixels = (uchar3 *)malloc(width * height * sizeof(uchar3));
	if (fread(pixels, sizeof(uchar3), width * height, f) != (size_t)(width * height))
	{
		printf("Cannot read pixels of %s\n", fileName);
		exit(EXIT_FAILURE);
	}
	fclose(f);
	return true;
}

void writeFrame(uchar3 * pixels, int width, int height, const char * fileName)
{
	FILE * f = fopen(fileName, "wb");
	if (f == NULL)
	{
		printf("Cannot write %s\n", fileName);
		exit(EXIT_FAILURE);
	}
	fprintf(f, "P6\n%i %i\n255\n", width, height);
	fwrite(pixels, sizeof(uchar3), width * height, f);
	fclose(f);
}

// ========================================
// Frame processing (provided): "old film" effect
//   sepia tone + vignette + contrast curve.
// "intensity" = number of small contrast steps per pixel.
// The visual result is almost the same for any intensity,
// but the amount of computation grows linearly with it.
// ========================================
__host__ __device__ inline uchar3 processPixel(uchar3 p, int r, int c, int width, int height,
		int intensity)
{
	float R = p.x / 255.0f, G = p.y / 255.0f, B = p.z / 255.0f;

	// Sepia
	float sr = fminf(0.393f * R + 0.769f * G + 0.189f * B, 1.0f);
	float sg = fminf(0.349f * R + 0.686f * G + 0.168f * B, 1.0f);
	float sb = fminf(0.272f * R + 0.534f * G + 0.131f * B, 1.0f);

	// Contrast: many small steps toward the smoothstep curve x*x*(3-2x)
	float a = 1.0f / intensity;
	for (int k = 0; k < intensity; k++)
	{
		sr += a * (sr * sr * (3.0f - 2.0f * sr) - sr);
		sg += a * (sg * sg * (3.0f - 2.0f * sg) - sg);
		sb += a * (sb * sb * (3.0f - 2.0f * sb) - sb);
	}

	// Vignette: darker toward the corners
	float dx = (c - 0.5f * width) / (0.5f * width);
	float dy = (r - 0.5f * height) / (0.5f * height);
	float v = 1.0f - 0.35f * (dx * dx + dy * dy);

	uchar3 out;
	out.x = (unsigned char)(fminf(fmaxf(sr * v, 0.0f), 1.0f) * 255.0f + 0.5f);
	out.y = (unsigned char)(fminf(fmaxf(sg * v, 0.0f), 1.0f) * 255.0f + 0.5f);
	out.z = (unsigned char)(fminf(fmaxf(sb * v, 0.0f), 1.0f) * 255.0f + 0.5f);
	return out;
}

__global__ void processFrameKernel(uchar3 * inPixels, uchar3 * outPixels,
		int width, int height, int intensity)
{
	int c = blockIdx.x * blockDim.x + threadIdx.x;
	int r = blockIdx.y * blockDim.y + threadIdx.y;
	if (r < height && c < width)
		outPixels[r * width + c] = processPixel(inPixels[r * width + c], r, c, width, height, intensity);
}

void processFrameHost(uchar3 * inPixels, uchar3 * outPixels, int width, int height, int intensity)
{
	for (int r = 0; r < height; r++)
		for (int c = 0; c < width; c++)
			outPixels[r * width + c] = processPixel(inPixels[r * width + c], r, c, width, height, intensity);
}

// Block and grid size used by all versions
const dim3 blockSize(32, 8);
dim3 getGridSize(int width, int height)
{
	return dim3((width - 1) / blockSize.x + 1, (height - 1) / blockSize.y + 1);
}

// ========================================
// PART A: Sequential (no streams)
// Used twice: with pageable host memory and with pinned host memory
// ========================================
float processSequential(uchar3 ** h_in, uchar3 ** h_out, int nFrames,
		int width, int height, int intensity)
{
	size_t frameSize = width * height * sizeof(uchar3);
	dim3 gridSize = getGridSize(width, height);
	GpuTimer timer;

	// TODO: Allocate device memory for ONE input frame and ONE output frame
	uchar3 * d_in, * d_out;
	// TODO
	CHECK(cudaMalloc(&d_in, frameSize));
	CHECK(cudaMalloc(&d_out, frameSize));


	timer.Start();
	for (int f = 0; f < nFrames; f++)
	{
		// TODO:
		// 1. Copy frame f to the device (cudaMemcpy)
		// 2. Launch processFrameKernel
		// 3. Copy the result back to the host (cudaMemcpy)
		// TODO
		CHECK(cudaMemcpy(d_in, h_in[f], frameSize, cudaMemcpyHostToDevice));
		processFrameKernel<<<gridSize, blockSize>>>(d_in, d_out, width, height, intensity);
		CHECK(cudaGetLastError());
		CHECK(cudaMemcpy(h_out[f], d_out, frameSize, cudaMemcpyDeviceToHost));

	}
	timer.Stop();
	float time = timer.Elapsed();

	// TODO: Free device memory
	CHECK(cudaFree(d_in));
	CHECK(cudaFree(d_out));
	return time;
}

// ========================================
// PART B: Depth-first with streams
// Frame f is processed in stream (f % nStreams); each stream has its own
// device buffers. For each frame, issue H2D -> kernel -> D2H in its stream.
// ========================================
float processDepthFirst(uchar3 ** h_in, uchar3 ** h_out, int nFrames,
		int width, int height, int intensity, int nStreams)
{
	size_t frameSize = width * height * sizeof(uchar3);
	dim3 gridSize = getGridSize(width, height);
	GpuTimer timer;

	// TODO: Create nStreams streams and allocate device memory for each stream
	cudaStream_t * streams = (cudaStream_t *)malloc(nStreams * sizeof(cudaStream_t));
	uchar3 ** d_in = (uchar3 **)malloc(nStreams * sizeof(uchar3 *));
	uchar3 ** d_out = (uchar3 **)malloc(nStreams * sizeof(uchar3 *));
	// TODO
	for (int i = 0; i < nStreams; i++){
		CHECK(cudaStreamCreate(&streams[i]));
		CHECK(cudaMalloc(&d_in[i], frameSize));
		CHECK(cudaMalloc(&d_out[i], frameSize));
	}


	timer.Start();
	for (int f = 0; f < nFrames; f++)
	{
		// TODO: issue H2D (cudaMemcpyAsync) -> kernel -> D2H (cudaMemcpyAsync)
		// for frame f in stream (f % nStreams)
		// TODO
		int s = f % nStreams;
		CHECK(cudaMemcpyAsync(d_in[s], h_in[f], frameSize, cudaMemcpyHostToDevice, streams[s]));
		processFrameKernel<<<gridSize, blockSize, 0, streams[s]>>>(d_in[s], d_out[s], width, height, intensity);
		CHECK(cudaGetLastError());
		CHECK(cudaMemcpyAsync(h_out[f], d_out[s], frameSize, cudaMemcpyDeviceToHost, streams[s]));
	}
	// TODO: Wait for all streams to complete
	for (int i = 0; i < nStreams; i++){
		CHECK(cudaStreamSynchronize(streams[i]));
	}
	timer.Stop();
	float time = timer.Elapsed();

	// TODO: Destroy streams and free device memory
	for (int i = 0; i < nStreams; i++){
		CHECK(cudaStreamDestroy(streams[i]));
		CHECK(cudaFree(d_in[i]));
		CHECK(cudaFree(d_out[i]));
	}
	free(streams);
	free(d_in);
	free(d_out);
	return time;
}

// ========================================
// PART C: Breadth-first with streams
// Frames are processed in batches of nStreams frames (frame base + i in stream i).
// For each batch: issue ALL H2D copies, then ALL kernels, then ALL D2H copies.
// ========================================
float processBreadthFirst(uchar3 ** h_in, uchar3 ** h_out, int nFrames,
		int width, int height, int intensity, int nStreams)
{
	size_t frameSize = width * height * sizeof(uchar3);
	dim3 gridSize = getGridSize(width, height);
	GpuTimer timer;

	// TODO: Create nStreams streams and allocate device memory for each stream
	cudaStream_t * streams = (cudaStream_t *)malloc(nStreams * sizeof(cudaStream_t));
	uchar3 ** d_in = (uchar3 **)malloc(nStreams * sizeof(uchar3 *));
	uchar3 ** d_out = (uchar3 **)malloc(nStreams * sizeof(uchar3 *));
	// TODO
	for (int i = 0; i < nStreams; i++){
		CHECK(cudaStreamCreate(&streams[i]));
		CHECK(cudaMalloc(&d_in[i], frameSize));
		CHECK(cudaMalloc(&d_out[i], frameSize));
	}

	timer.Start();
	for (int base = 0; base < nFrames; base += nStreams)
	{
		int count = (nFrames - base < nStreams) ? nFrames - base : nStreams;
		// TODO: Phase 1: all H2D copies of this batch
		//       Phase 2: all kernels of this batch
		//       Phase 3: all D2H copies of this batch
		// TODO
		for (int i = 0; i < count; i++){
			CHECK(cudaMemcpyAsync(d_in[i], h_in[base + i], frameSize, cudaMemcpyHostToDevice, streams[i]));
		}
		for (int i = 0; i < count; i++){
			processFrameKernel<<<gridSize, blockSize, 0, streams[i]>>>(d_in[i], d_out[i], width, height, intensity);
			CHECK(cudaGetLastError());
		}
		for (int i = 0; i < count; i++){
			CHECK(cudaMemcpyAsync(h_out[base + i], d_out[i], frameSize, cudaMemcpyDeviceToHost, streams[i]));
		}
	}
	// TODO: Wait for all streams to complete
	for (int i = 0; i < nStreams; i++)
		CHECK(cudaStreamSynchronize(streams[i]));
	timer.Stop();
	float time = timer.Elapsed();

	// TODO: Destroy streams and free device memory
	for (int i = 0; i < nStreams; i++){
		CHECK(cudaStreamDestroy(streams[i]));
		CHECK(cudaFree(d_in[i]));
		CHECK(cudaFree(d_out[i]));
	}
	free(streams);
	free(d_in);
	free(d_out);
	return time;
}

// ========================================
// Verification: mean absolute error over all values of all frames
// ========================================
float computeError(uchar3 ** a, uchar3 ** b, int nFrames, int nPixels)
{
	double err = 0;
	for (int f = 0; f < nFrames; f++)
		for (int i = 0; i < nPixels; i++)
		{
			err += abs((int)a[f][i].x - (int)b[f][i].x);
			err += abs((int)a[f][i].y - (int)b[f][i].y);
			err += abs((int)a[f][i].z - (int)b[f][i].z);
		}
	return (float)(err / ((double)nFrames * nPixels * 3));
}

int main(int argc, char ** argv)
{
	if (argc != 5 && argc != 6)
	{
		printf("Usage: %s framesDir nFrames nStreams intensity [outDir]\n", argv[0]);
		return EXIT_FAILURE;
	}
	char * framesDir = argv[1];
	int nFrames = atoi(argv[2]);
	int nStreams = atoi(argv[3]);
	int intensity = atoi(argv[4]);
	char * outDir = (argc == 6) ? argv[5] : NULL;
	if (nFrames < 1 || nStreams < 1 || intensity < 1)
	{
		printf("nFrames, nStreams and intensity must be >= 1\n");
		return EXIT_FAILURE;
	}

	cudaDeviceProp prop;
	CHECK(cudaGetDeviceProperties(&prop, 0));
	printf("GPU: %s\n", prop.name);
	printf("Concurrent kernels supported: %s\n", prop.concurrentKernels ? "Yes" : "No");
	printf("Number of copy engines: %d\n\n", prop.asyncEngineCount);

	// Read the frames on disk: framesDir/frame_000.pnm, frame_001.pnm, ...
	int width = 0, height = 0, nFiles = 0;
	uchar3 * files[1000];
	char fileName[512];
	while (nFiles < 1000)
	{
		int w, h;
		snprintf(fileName, sizeof(fileName), "%s/frame_%03d.pnm", framesDir, nFiles);
		if (!readFrame(fileName, w, h, files[nFiles]))
			break;
		if (nFiles > 0 && (w != width || h != height))
		{
			printf("All frames must have the same size\n");
			return EXIT_FAILURE;
		}
		width = w;
		height = h;
		nFiles++;
	}
	if (nFiles == 0)
	{
		printf("No frame found in %s\n", framesDir);
		return EXIT_FAILURE;
	}
	int nPixels = width * height;
	size_t frameSize = nPixels * sizeof(uchar3);
	printf("Frames on disk: %d, frame size %i x %i (%.2f MB)\n", nFiles, width, height,
			frameSize / 1024.0 / 1024.0);
	printf("Processing %d frames (frames are repeated if nFrames > %d), %d streams, intensity %d\n\n",
			nFrames, nFiles, nStreams, intensity);

	// Pageable host memory (malloc): input frames and output of the sequential version
	uchar3 ** h_in_pageable = (uchar3 **)malloc(nFrames * sizeof(uchar3 *));
	uchar3 ** h_out_pageable = (uchar3 **)malloc(nFrames * sizeof(uchar3 *));
	for (int f = 0; f < nFrames; f++)
	{
		h_in_pageable[f] = files[f % nFiles];
		h_out_pageable[f] = (uchar3 *)malloc(frameSize);
	}

	// Pinned host memory: inputs and outputs of the other versions
	uchar3 ** h_in = (uchar3 **)malloc(nFrames * sizeof(uchar3 *));
	uchar3 ** h_out_pinned = (uchar3 **)malloc(nFrames * sizeof(uchar3 *));
	uchar3 ** h_out_df = (uchar3 **)malloc(nFrames * sizeof(uchar3 *));
	uchar3 ** h_out_bf = (uchar3 **)malloc(nFrames * sizeof(uchar3 *));
	for (int f = 0; f < nFrames; f++)
	{
		// TODO: allocate PINNED host memory (frameSize bytes) for
		// h_in[f], h_out_pinned[f], h_out_df[f], h_out_bf[f]
		// TODO
		CHECK(cudaMallocHost((void **)&h_in[f], frameSize));
		CHECK(cudaMallocHost((void **)&h_out_pinned[f], frameSize));
		CHECK(cudaMallocHost((void **)&h_out_df[f], frameSize));
		CHECK(cudaMallocHost((void **)&h_out_bf[f], frameSize));
		memcpy(h_in[f], files[f % nFiles], frameSize);
	}

	// Warm-up: create the CUDA context and load the kernel before timing
	uchar3 * d_warm;
	CHECK(cudaMalloc(&d_warm, frameSize));
	processFrameKernel<<<getGridSize(width, height), blockSize>>>(d_warm, d_warm, width, height, 1);
	CHECK(cudaGetLastError());
	CHECK(cudaDeviceSynchronize());
	CHECK(cudaFree(d_warm));

	// Run all versions
	float timeSeqPageable = processSequential(h_in_pageable, h_out_pageable, nFrames, width, height, intensity);
	printf("Sequential, pageable memory: %10.2f ms\n", timeSeqPageable);
	float timeSeqPinned = processSequential(h_in, h_out_pinned, nFrames, width, height, intensity);
	printf("Sequential, pinned memory:   %10.2f ms\n", timeSeqPinned);
	float timeDF = processDepthFirst(h_in, h_out_df, nFrames, width, height, intensity, nStreams);
	printf("Depth-first, %2d streams:     %10.2f ms\n", nStreams, timeDF);
	float timeBF = processBreadthFirst(h_in, h_out_bf, nFrames, width, height, intensity, nStreams);
	printf("Breadth-first, %2d streams:   %10.2f ms\n", nStreams, timeBF);

	// Verify: host reference for the first and the last frame,
	// then all device versions against the sequential (pageable) version
	printf("\n=== VERIFICATION ===\n");
	uchar3 * hostRef[2];
	int checkFrames[2] = {0, nFrames - 1};
	uchar3 * devFrames[2];
	for (int k = 0; k < 2; k++)
	{
		hostRef[k] = (uchar3 *)malloc(frameSize);
		processFrameHost(h_in_pageable[checkFrames[k]], hostRef[k], width, height, intensity);
		devFrames[k] = h_out_pageable[checkFrames[k]];
	}
	float errHost = computeError(devFrames, hostRef, 2, nPixels);
	float errPinned = computeError(h_out_pinned, h_out_pageable, nFrames, nPixels);
	float errDF = computeError(h_out_df, h_out_pageable, nFrames, nPixels);
	float errBF = computeError(h_out_bf, h_out_pageable, nFrames, nPixels);
	printf("Sequential vs host (first and last frame): %f\n", errHost);
	printf("Pinned vs sequential:        %f\n", errPinned);
	printf("Depth-first vs sequential:   %f\n", errDF);
	printf("Breadth-first vs sequential: %f\n", errBF);
	if (errHost < 0.01f && errPinned == 0 && errDF == 0 && errBF == 0)
		printf("CORRECT :)\n");
	else
		printf("INCORRECT :(\n");

	// Performance summary
	printf("\n=== SUMMARY ===\n");
	printf("Sequential, pageable:  %10.2f ms\n", timeSeqPageable);
	printf("Sequential, pinned:    %10.2f ms  (%.2fx)\n", timeSeqPinned, timeSeqPageable / timeSeqPinned);
	printf("Depth-first:           %10.2f ms  (%.2fx)\n", timeDF, timeSeqPageable / timeDF);
	printf("Breadth-first:         %10.2f ms  (%.2fx)\n", timeBF, timeSeqPageable / timeBF);

	// Write the output frames of the depth-first version (one per frame on disk)
	if (outDir != NULL)
	{
		int nWrite = nFrames < nFiles ? nFrames : nFiles;
		for (int f = 0; f < nWrite; f++)
		{
			snprintf(fileName, sizeof(fileName), "%s/frame_%03d.pnm", outDir, f);
			writeFrame(h_out_df[f], width, height, fileName);
		}
		printf("\nWrote %d output frames to %s/\n", nWrite, outDir);
	}

	// Free memories
	for (int f = 0; f < nFrames; f++)
	{
		free(h_out_pageable[f]);
		// TODO: free the pinned host memory
		CHECK(cudaFreeHost(h_in[f]));
		CHECK(cudaFreeHost(h_out_pinned[f]));
		CHECK(cudaFreeHost(h_out_df[f]));
		CHECK(cudaFreeHost(h_out_bf[f]));

	}
	for (int k = 0; k < nFiles; k++)
		free(files[k]);
	for (int k = 0; k < 2; k++)
		free(hostRef[k]);
	free(h_in_pageable);
	free(h_out_pageable);
	free(h_in);
	free(h_out_pinned);
	free(h_out_df);
	free(h_out_bf);
	return 0;
}
