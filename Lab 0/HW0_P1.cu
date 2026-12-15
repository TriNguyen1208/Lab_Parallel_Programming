#include <stdio.h>

void printDeviceInfo()
{
    cudaDeviceProp devProv;
    cudaGetDeviceProperties(&devProv, 0);
    printf("**********GPU info**********\n");
    printf("GPU card's name: %s\n", devProv.name);
    printf("GPU computation capabilities: %d.%d\n", devProv.major, devProv.minor);
    printf("Maximum number of block dimensions: [%d, %d, %d]\n", 
               devProv.maxThreadsDim[0], devProv.maxThreadsDim[1], devProv.maxThreadsDim[2]);
    printf("Maximum number of grid dimensions: [%d, %d, %d]\n", 
               devProv.maxGridSize[0], devProv.maxGridSize[1], devProv.maxGridSize[2]);
    printf("GPU Memory: %zu bytes\n", devProv.totalGlobalMem);
    printf("Amount of constant memory: %zu bytes\n", 
               devProv.totalConstMem);
    printf("Amount of shared memory per block: %zu bytes\n", 
               devProv.sharedMemPerBlock);
    printf("Warp size: %d\n", devProv.warpSize);
    printf("****************************\n");
}

int main(){
    printDeviceInfo();
    return 0;
}