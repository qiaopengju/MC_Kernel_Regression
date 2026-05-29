#include <torch/extension.h>

#include <cuda.h>

#include <iostream>
#include <cmath>

#define CUDA_1D_KERNEL_LOOP(i, n)                            \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; \
            i += blockDim.x * gridDim.x) 

#define CUDA_OCCUPANCY_BLOCK(grid_size, block_size, array_size, func)            \
{                                                                                \
    int min_grid_size;                                                           \
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, func, 0, 0); \
    grid_size = (array_size + block_size - 1) / block_size;                      \
}


#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort)
            exit(code);
    }
}


// ***************************************************************
// CALCULATE KERNEL
// ***************************************************************

__device__ float norm2(const float* x, const float* y, int dim)
{
    float ret = 0.0f;
    for (int i = 0; i < dim; i++)
        ret += (x[i] - y[i]) * (x[i] - y[i]);
    return ret;
}


// cuda calculate kernel forward
__global__ void cal_kernel_kernel(
        const float* aff_b,
        const float* aff_c,
        const float* aff_f,
        float* ret,
        const int grid_size,
        const int k_size,
        const int half_k,
        const int k_sq,
        const int fea_dim,
        const int batch,
        const int height,
        const int width)
{
    CUDA_1D_KERNEL_LOOP(i, grid_size)
    {
        const int w = i % width;
        const int h = (i / width) % height;
        const int b = (i / (width * height)) % batch;

        int kernel_base = k_sq * i;
        for (int jjo = -half_k; jjo <= half_k; jjo++)
        {
            int yyo = h + jjo;
            if (yyo < 0 || yyo > height - 1) 
                continue;
            for (int iio = -half_k; iio <= half_k; iio++)
            {
                int xxo = w + iio;
                if (xxo < 0 || xxo > width - 1) 
                    continue;
                int kernel_idx = (iio + half_k) + (jjo + half_k) * k_size + kernel_base;
                if (iio == 0 && jjo == 0)
                {
                    ret[kernel_idx] = aff_c[i];
                }
                else
                {
                    int neibour_idx = xxo + yyo*width + b*width*height;
                    ret[kernel_idx] = exp(-norm2(&aff_f[neibour_idx*fea_dim], &aff_f[i*fea_dim], fea_dim) / (aff_b[i] + 1e-8f));
                }
            }
        }
    }
}


// cuda calculate kernel backward(aff_b, aff_c)
__global__ void cal_kernel_bc_grad_kernel(
        const float* aff_b,
        const float* aff_c,
        const float* aff_f,
        const float* weights,
        const float* d_w,
        float* d_b,
        float* d_c,
        const int grid_size,
        const int k_size,
        const int half_k,
        const int k_sq,
        const int fea_dim,
        const int batch,
        const int height,
        const int width)
{
    CUDA_1D_KERNEL_LOOP(i, grid_size)
    {
        const int w = i  % width;
        const int h = (i / width) % height;
        const int b = (i / (width * height)) % batch;

        int kernel_base = k_sq * i;
        for (int jjo = -half_k; jjo <= half_k; jjo++)
        {
            int yyo = h + jjo;
            if (yyo < 0 || yyo > height - 1)
                continue;
                
            for (int iio = -half_k; iio <= half_k; iio++)
            {
                int xxo = w + iio;
                if (xxo < 0 || xxo > width - 1)
                    continue;

                int kernel_idx = (iio + half_k) + (jjo + half_k) * k_size + kernel_base;
                int grid_idx = xxo + yyo * width + b * width * height;
                if (iio == 0 && jjo == 0)
                {
                    d_c[i] += d_w[kernel_idx]/* * 1.0f */;
                }
                else
                {
                    d_b[i] += d_w[kernel_idx] * weights[kernel_idx] * \
                              norm2(&aff_f[fea_dim*i], &aff_f[fea_dim*grid_idx], fea_dim) / \
                              (aff_b[i] * aff_b[i] + 1e-8);
                }
            }
        }

    }
}


// cuda calculate kernel backward(aff_f)
__global__ void cal_kernel_f_grad_kernel(
        const float* aff_b,
        const float* aff_f,
        const float* weights,
        const float* d_w,
        float* d_f,
        const int grid_size,
        const int k_size,
        const int half_k,
        const int k_sq,
        const int fea_dim,
        const int batch,
        const int height,
        const int width)
{
    CUDA_1D_KERNEL_LOOP(i, grid_size)
    {
        const int c = i % fea_dim;
        const int w = (i / fea_dim)  % width;
        const int h = (i / (fea_dim * width )) % height;
        const int b = (i / (fea_dim * width * height)) % batch;
        const int grid_idx_i = floor(i / fea_dim);

        int kernel_base_i = k_sq * grid_idx_i;
        for (int iio = -half_k; iio <= half_k; iio++)
        {
            int xxo = w + iio;
            if (xxo < 0 || xxo > width - 1)
                continue;
            for (int jjo = -half_k; jjo <= half_k; jjo++)
            {
                int yyo = h + jjo;
                if (yyo < 0 || yyo > height - 1)
                    continue;
                int grid_idx_j = xxo + yyo * width + b * width * height;
                int kernel_base_j = grid_idx_j * k_sq;
                int kernel_idx_i = (iio + half_k) + (jjo + half_k) * k_size + kernel_base_i;
                int kernel_idx_j = (-iio + half_k) + (-jjo + half_k) * k_size + kernel_base_j;

                d_f[i] += d_w[kernel_idx_i] * weights[kernel_idx_i] * \
                        2 * (aff_f[grid_idx_j*fea_dim+c] - aff_f[i]) / (aff_b[grid_idx_i] + 1e-8f);
                d_f[i] += d_w[kernel_idx_j] * weights[kernel_idx_j] * \
                        2 * (aff_f[grid_idx_j*fea_dim+c] - aff_f[i]) / (aff_b[grid_idx_j] + 1e-8f);
            }
        }
    }
}


// calculate kernel forward interface
__host__ void cal_kernel_launcher (
        const float* aff_b,
        const float* aff_c,
        const float* aff_f,
        float* ret,
        const int64_t array_size, 
        const int64_t k_size,
        const int64_t fea_dim,
        const int64_t batch,
        const int64_t height,
        const int64_t width)
{
    if (array_size > 0)
    {
        const int64_t half_k = k_size / 2;
        const int64_t k_sq = k_size * k_size;

        int grid_size, block_size;
        CUDA_OCCUPANCY_BLOCK(grid_size, block_size, array_size, cal_kernel_kernel);
        // int block_size;
        // int min_grid_size;
        // cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, cal_kernel_kernel, 0, 0);
        // int grid_size = (array_size + block_size - 1) / block_size;

        cal_kernel_kernel<<<grid_size, block_size>>> (
            aff_b,
            aff_c,
            aff_f,
            ret,
            array_size,
            k_size,
            half_k,
            k_sq,
            fea_dim,
            batch,
            height,
            width);
    }
    gpuErrchk(cudaPeekAtLastError());
}


// calculate kernel backward interface
__host__ void cal_kernel_grad_launcher(
    const float* aff_b,
    const float* aff_c,
    const float* aff_f,
    const float* weights,
    const float* d_w,
    float* d_b,
    float* d_c,
    float* d_f,
    const int64_t array_size,
    const int64_t k_size,
    const int64_t fea_dim,
    const int64_t batch,
    const int64_t height,
    const int64_t width)
{
    if (array_size > 0)
    {
        const int64_t half_k = k_size / 2;
        const int64_t k_sq = k_size * k_size;

        int grid_size, block_size;
        CUDA_OCCUPANCY_BLOCK(grid_size, block_size, array_size, cal_kernel_bc_grad_kernel);

        cal_kernel_bc_grad_kernel<<<grid_size, block_size>>> (
            aff_b,
            aff_c,
            aff_f,
            weights,
            d_w,
            d_b,
            d_c,
            array_size,
            k_size,
            half_k,
            k_sq,
            fea_dim,
            batch,
            height,
            width);

        int fea_grid_size = array_size * fea_dim;
        CUDA_OCCUPANCY_BLOCK(grid_size, block_size, fea_grid_size, cal_kernel_f_grad_kernel);

        cal_kernel_f_grad_kernel<<<grid_size, block_size>>> (
            aff_b,
            aff_f,
            weights,
            d_w,
            d_f,
            fea_grid_size,
            k_size,
            half_k,
            k_sq,
            fea_dim,
            batch,
            height,
            width);
    }
    gpuErrchk(cudaPeekAtLastError());
}


// ***************************************************************
// KERNEL FILTER
// ***************************************************************

// cuda kernel filter forward
__global__ void kernel_filter_kernel(
        const float* grid,
        const float* kernel,
        float* ret,
        int grid_size,
        int k_size,
        int half_k,
        int k_sq,
        int batch,
        int height,
        int width,
        int channels)
{
    CUDA_1D_KERNEL_LOOP(i, grid_size)
    {
        const int c = i % channels;
        const int w = (i / channels) % width;
        const int h = (i / (channels * width)) % height;
        const int b = (i / (channels * width * height)) % batch;

        int sx = channels;
        int sy = channels * width;
        int sb = channels * width * height;

        float kernel_sum = 0.0f;

        int kernel_base = k_sq * (w + h*width + b*width*height);
        for (int jjo = -half_k; jjo <= half_k; jjo++)
        {
            int yyo = h + jjo;
            if (yyo < 0 || yyo > height - 1)
                continue;
            for (int iio = -half_k; iio <= half_k; iio++)
            {
                int xxo = w + iio;
                if (xxo < 0 || xxo > width - 1)
                    continue;

                int kernel_idx = (iio + half_k) + (jjo + half_k) * k_size + kernel_base;
                int grid_idx = c + xxo * sx + yyo * sy + b * sb;
                ret[i] += grid[grid_idx] * kernel[kernel_idx];
                kernel_sum += kernel[kernel_idx];
            }
        }
        ret[i] /= kernel_sum + 1e-8f;
    }
}


// cuda kernel filter backward (radiance)
__global__ void kernel_filter_grad_radiance_kernel(
        const float* grid,
        const float* kernel,
        const float* backprop,
        float* d_grid,
        int grid_size,
        int k_size,
        int half_k,
        int k_sq,
        int batch,
        int height,
        int width,
        int channels)
{
    CUDA_1D_KERNEL_LOOP(i, grid_size)
    {
        const int c = i % channels;
        const int w = (i / channels) % width;
        const int h = (i / (channels * width)) % height;
        const int b = (i / (channels * width * height)) % batch;

        int sx = channels;
        int sy = channels * width;
        int sb = channels * width * height;
        float out_value = 0.0f;
        int kernel_base = k_sq * width * height * b;

        for (int jjo = -half_k; jjo <= half_k; jjo++)
        {
            int yyo = h + jjo;
            if (yyo < 0 || yyo > height - 1)
                continue;
            for (int iio = -half_k; iio <= half_k; iio++)
            {
                int xxo = w + iio;
                if (xxo < 0 || xxo > width - 1)
                    continue;
                int kernel_idx = (-iio + half_k) + (-jjo + half_k) * k_size + \
                                 k_sq * xxo +
                                 k_sq * width * yyo + kernel_base;

                float part1 = grid[i] > 0 ? kernel[kernel_idx] : 0;
                float part2 = 0.0;

                for (int jji = -half_k; jji <= half_k; jji++)
                {
                    int yyi = yyo + jji;
                    if (yyi < 0 || yyi > height - 1)
                        continue;
                    for (int iii = -half_k; iii <= half_k; iii++)
                    {
                        int xxi = xxo + iii;
                        if (xxi < 0 || xxi > width - 1)
                            continue;

                        int grid_idx_i = c + xxi * sx + yyi * sy + b * sb;
                        int kernel_idx_i = (iii + half_k) + (jji + half_k) * k_size +
                                           k_sq * xxo + k_sq * width * yyo + kernel_base;
                        if (grid[grid_idx_i] > 0)
                        {
                            part2 += kernel[kernel_idx_i];
                        }
                    }
                }
                int grid_idx = c + xxo * sx + yyo * sy + b * sb;
                out_value += backprop[grid_idx] * part1 / (part2 + 1e-8f);
            }
        }
        d_grid[i] = out_value;
    }
}


__global__ void kernel_filter_grad_kernel_kernel(
    const float* grid,
    const float* kernel,
    const float* backprop,
    float* d_kernel,
    const int grid_size,
    const int k_size,
    const int half_k,
    const int k_sq,
    const int batch,
    const int height,
    const int width,
    const int channels
)
{
    CUDA_1D_KERNEL_LOOP(i, grid_size)
    {
        const int k = i % k_sq;
        const int w = (i / k_sq) % width;
        const int h = (i / (k_sq * width)) % height;
        const int b = (i / (k_sq * width * height)) % batch;

        const int sx = channels;
        const int sy = channels * width;
        const int sb = channels * width * height;

        float ret = 0.0f;
        int kernel_base = i - k;
        int xxo = w + k % k_size - half_k;
        int yyo = h + k / k_size - half_k;
        if (xxo < 0 || xxo > width - 1 || yyo < 0 || yyo > height - 1)
        {
            ret = 0.0f;
        }
        else
        {
            for ( int cc = 0; cc < channels; cc++)
            {
                float kernel_sum = 0.0f;
                float weighted_avg = 0.0f;

                int grid_idx = cc + sx * xxo + sy * yyo + sb * b;
                if (grid[grid_idx] > 0)
                {
                    for (int jji = -half_k; jji <= half_k; jji++)
                    {
                        int yyi = h + jji;
                        if (yyi < 0 || yyi > height - 1)
                            continue;
                        for (int iii = -half_k; iii <= half_k; iii++)
                        {
                            int xxi = w + iii;
                            if (xxi < 0 || xxi > width - 1)
                                continue;
                            int grid_idx_i = cc + sx * xxi + sy * yyi + sb * b;
                            int kernel_idx_i = (iii + half_k) + (jji + half_k) * k_size + kernel_base;
                            if (grid[grid_idx_i] > 0)
                            {
                                kernel_sum += kernel[kernel_idx_i];
                                weighted_avg += grid[grid_idx_i] * kernel[kernel_idx_i];
                            }
                        }
                    }
                    int grid_idx_bp = cc + sx * w + sy * h + sb * b;
                    ret += backprop[grid_idx_bp] * (grid[grid_idx] * kernel_sum - 1.0f * weighted_avg) / (kernel_sum * kernel_sum + 1e-8f);
                }
            }
        }
        d_kernel[i] = ret;
    }
}



// kernel filter forward interface
__host__ void kernel_filter_launcher (
        const float* grid,
        const float* kernel,
        float* ret,
        const int64_t array_size, 
        const int64_t k_size,
        const int64_t batch,
        const int64_t height,
        const int64_t width,
        const int64_t channels
        )
{
    if (array_size > 0)
    {
        const int64_t half_k = k_size / 2;
        const int64_t k_sq = k_size * k_size;

        int grid_size, block_size;
        CUDA_OCCUPANCY_BLOCK(grid_size, block_size, array_size, kernel_filter_kernel);

        kernel_filter_kernel<<<grid_size, block_size>>> (
            grid,
            kernel,
            ret,
            array_size,
            k_size,
            half_k,
            k_sq,
            batch,
            height,
            width,
            channels);
    }
    gpuErrchk(cudaPeekAtLastError());
}


// kernel filter backward interface
__host__ void kernel_filter_grad_launcher (
        const float* grid,
        const float* kernel,
        const float* backprop,
        float* d_grid,
        float* d_kernel,
        const int64_t array_size, 
        const int64_t k_size,
        const int64_t batch,
        const int64_t height,
        const int64_t width,
        const int64_t channels
        )
{
    if (array_size > 0)
    {
        const int64_t half_k = k_size / 2;
        const int64_t k_sq = k_size * k_size;

        int grid_size, block_size;
        CUDA_OCCUPANCY_BLOCK(grid_size, block_size, array_size, kernel_filter_grad_radiance_kernel);

        kernel_filter_grad_radiance_kernel<<<grid_size, block_size>>> (
            grid,
            kernel,
            backprop,
            d_grid,
            array_size,
            k_size,
            half_k,
            k_sq,
            batch,
            height,
            width,
            channels
        );

        int grid_kernel_size = batch * height * width * k_sq;
        CUDA_OCCUPANCY_BLOCK(grid_size, block_size, grid_kernel_size, kernel_filter_grad_kernel_kernel);

        kernel_filter_grad_kernel_kernel<<<grid_size, block_size>>> (
            grid,
            kernel,
            backprop,
            d_kernel,
            grid_kernel_size,
            k_size,
            half_k,
            k_sq,
            batch,
            height,
            width,
            channels
        );
    }
    gpuErrchk(cudaPeekAtLastError());
}