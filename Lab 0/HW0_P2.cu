#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

double seconds() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define CHECK(call)                                                \
{                                                                  \
    const cudaError_t error = call;                                \
    if (error != cudaSuccess)                                      \
    {                                                              \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__);     \
        fprintf(stderr, "code: %d, reason: %s\n", error,           \
                cudaGetErrorString(error));                        \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
}

// Cộng vector ở host
void addVectorHost(const float *in1, const float *in2, float *out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = in1[i] + in2[i];
    }
}

//Cộng vector ở device version 1
__global__ void addVectorKernel_V1(const float *in1, const float *in2, float *out, int n) {
    int start = 2 * blockIdx.x * blockDim.x;
    
    int i1 = start + threadIdx.x;
    if (i1 < n) {
        out[i1] = in1[i1] + in2[i1];
    }

    int i2 = start + blockDim.x + threadIdx.x;
    if (i2 < n) {
        out[i2] = in1[i2] + in2[i2];
    }
}

// Cộng vector ở device version 2
__global__ void addVectorKernel_V2(const float *in1, const float *in2, float *out, int n) {
    int start = 2 * blockIdx.x * blockDim.x;

    int i1 = start + 2 * threadIdx.x;
    if (i1 < n) {
        out[i1] = in1[i1] + in2[i1];
    }

    int i2 = start + 2 * threadIdx.x + 1;
    if (i2 < n) {
        out[i2] = in1[i2] + in2[i2];
    }
}

int main(int argc, char **argv) {
    if(argc <= 1){
        printf("Lỗi: Không đủ tham số đầu vào");
        return 0;
    }
    int n = atoi(argv[1]);

    size_t bytes = n * sizeof(float);
    float *in1 = (float*) malloc(bytes);
    float *in2 = (float*) malloc(bytes);
    float *out = (float*) malloc(bytes);

    //Thêm vào random vector có size là n
    srand((unsigned int)time(NULL));
    for (int i = 0; i < n; ++i) {
        in1[i] = (float)rand() / RAND_MAX;
        in2[i] = (float)rand() / RAND_MAX;
    }

    // Cấu hình block và grid size
    int blockSize = 256;
    int elementsPerBlock = 2 * blockSize;
    int gridSize = (n + elementsPerBlock - 1) / elementsPerBlock;

    // ************************ Cộng 2 vector ở host ************************
    double start_host = seconds();
    addVectorHost(in1, in2, out, n);
    double time_host = seconds() - start_host;
    // *******************************************************************

    // ************************ Cấp phát và copy sang GPU *****************
    float *d_in1, *d_in2, *d_out;
    CHECK(cudaMalloc(&d_in1, bytes));
    CHECK(cudaMalloc(&d_in2, bytes));
    CHECK(cudaMalloc(&d_out, bytes));

    CHECK(cudaMemcpy(d_in1, in1, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_in2, in2, bytes, cudaMemcpyHostToDevice));
    // *******************************************************************

    // ****************** Cộng 2 vector ở device version 1 ******************
    double start_v1 = seconds();
    addVectorKernel_V1<<<gridSize, blockSize>>>(d_in1, d_in2, d_out, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    double time_v1 = seconds() - start_v1;

    // Kiểm tra kết quả Version 1
    CHECK(cudaMemcpy(out, d_out, bytes, cudaMemcpyDeviceToHost));

    // Xóa kết quả trên d_out trước khi chạy Version 2
    CHECK(cudaMemset(d_out, 0, bytes));
    // *******************************************************************

    // ****************** Cộng 2 vector ở device version 2 ******************
    double start_v2 = seconds();
    addVectorKernel_V2<<<gridSize, blockSize>>>(d_in1, d_in2, d_out, n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    double time_v2 = seconds() - start_v2;

    // Kiểm tra kết quả Version 2
    CHECK(cudaMemcpy(out, d_out, bytes, cudaMemcpyDeviceToHost));
    // *******************************************************************

    printf("%-10d | %15.6f s | %15.6f s | %15.6f s\n", 
           n, time_host, time_v1, time_v2);
    
    // ****************** Giải phóng bộ nhớ GPU và Host ******************
    CHECK(cudaFree(d_in1));
    CHECK(cudaFree(d_in2));
    CHECK(cudaFree(d_out));

    free(in1);
    free(in2);
    free(out);
    // *******************************************************************
    return 0;
}
