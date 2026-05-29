#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

#include <iostream>
#include <vector>
#include <cmath>

void cal_kernel_launcher(
    const float* aff_b,
    const float* aff_c,
    const float* aff_f,
    float* ret,
    const int64_t grid_size,
    const int64_t k_size,
    const int64_t fea_dim,
    const int64_t batch,
    const int64_t height,
    const int64_t width
);

void cal_kernel_grad_launcher(
    const float* aff_b,
    const float* aff_c,
    const float* aff_f,
    const float* weights,
    const float* d_w,
    float* d_b,
    float* d_c,
    float* d_f,
    const int64_t grid_size,
    const int64_t k_size,
    const int64_t fea_dim,
    const int64_t batch,
    const int64_t height,
    const int64_t width
);

void kernel_filter_launcher(
    const float* grid,
    const float* kernel,
    float* ret,
    const int64_t grid_size,
    const int64_t k_size,
    const int64_t batch,
    const int64_t height,
    const int64_t width,
    const int64_t channels
);

void kernel_filter_grad_launcher(
    const float* grid,
    const float* kernel,
    const float* backprop,
    float* d_grid,
    float* d_kernel,
    const int64_t grid_size,
    const int64_t k_size,
    const int64_t batch,
    const int64_t height,
    const int64_t width,
    const int64_t channels
);

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

torch::Tensor cal_kernel(
        torch::Tensor aff_b,
        torch::Tensor aff_c,
        torch::Tensor aff_f,
        const int64_t k_size)
{
    CHECK_INPUT(aff_b);
    CHECK_INPUT(aff_c);
    CHECK_INPUT(aff_f);

    torch::Device device = aff_f.device();

    auto shape = aff_f.sizes();
    const int64_t batch = shape[0];
    const int64_t height = shape[1];
    const int64_t width = shape[2];
    const int64_t fea_dim = shape[3];
    auto ret = torch::zeros({batch, height, width, k_size*k_size}).to(device);
    int64_t grid_size = batch * height * width;

    // a device guard is needed for custom CUDA extensions.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(aff_b));
    cal_kernel_launcher(
        aff_b.data_ptr<float>(),
        aff_c.data_ptr<float>(),
        aff_f.data_ptr<float>(),
        ret.data_ptr<float>(),
        grid_size,
        k_size,
        fea_dim,
        batch,
        height,
        width);

    return ret;
}

std::vector<torch::Tensor> cal_kernel_grad(
        torch::Tensor aff_b,
        torch::Tensor aff_c,
        torch::Tensor aff_f,
        torch::Tensor weights,
        const int64_t k_size,
        torch::Tensor d_w)
{
    CHECK_INPUT(aff_f);
    CHECK_INPUT(aff_c);
    CHECK_INPUT(aff_b);
    CHECK_INPUT(d_w);
    // a device guard is needed for custom CUDA extensions.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(aff_b));

    torch::Device device = aff_f.device();

    auto shape = aff_f.sizes();
    const int64_t batch = shape[0];
    const int64_t height = shape[1];
    const int64_t width = shape[2];
    const int64_t fea_dim = shape[3];

    auto d_b = torch::zeros({batch, height, width, 1}).to(device);
    auto d_c = torch::zeros({batch, height, width, 1}).to(device);
    auto d_f = torch::zeros({batch, height, width, fea_dim}).to(device);

    // int64_t grid_size = batch * height * width * (k_size*k_size);
    int64_t grid_size = batch * height * width;

    cal_kernel_grad_launcher(
        aff_b.data_ptr<float>(),
        aff_c.data_ptr<float>(),
        aff_f.data_ptr<float>(),
        weights.data_ptr<float>(),
        d_w.data_ptr<float>(),
        d_b.data_ptr<float>(),
        d_c.data_ptr<float>(),
        d_f.data_ptr<float>(),
        grid_size,
        k_size,
        fea_dim,
        batch,
        height,
        width
    );

    return { d_b, d_c, d_f };
}

torch::Tensor kernel_filter(
        torch::Tensor radiance,
        torch::Tensor kernel)
{
    CHECK_INPUT(radiance);
    CHECK_INPUT(kernel);
    // a device guard is needed for custom CUDA extensions.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(radiance));

    torch::Device device = radiance.device();

    auto shape = radiance.sizes();
    const int64_t batch = shape[0];
    const int64_t height = shape[1];
    const int64_t width = shape[2];
    const int64_t channels = shape[3];
    const int64_t k_size = int(sqrt(kernel.sizes()[3]));

    torch::Tensor ret = torch::zeros_like(radiance).to(device);

    int64_t grid_size = batch * height * width * channels;
    kernel_filter_launcher(
        radiance.data_ptr<float>(),
        kernel.data_ptr<float>(),
        ret.data_ptr<float>(),
        grid_size,
        k_size,
        batch,
        height,
        width,
        channels
    );

    return ret;
}


std::vector<torch::Tensor> kernel_filter_grad(
    torch::Tensor radiance,
    torch::Tensor kernel,
    torch::Tensor backprop)
{
    CHECK_INPUT(radiance);
    CHECK_INPUT(kernel);
    // a device guard is needed for custom CUDA extensions.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(radiance));

    torch::Device device = radiance.device();

    auto shape = radiance.sizes();
    const int64_t batch = shape[0];
    const int64_t height = shape[1];
    const int64_t width = shape[2];
    const int64_t channels = shape[3];
    const int64_t k_size = int(sqrt(kernel.sizes()[3]));

    torch::Tensor d_grid = torch::zeros_like(radiance).to(device);
    torch::Tensor d_kernel = torch::zeros_like(kernel).to(device);

    int64_t grid_size = batch * height * width * channels;
    kernel_filter_grad_launcher(
        radiance.data_ptr<float>(),
        kernel.data_ptr<float>(),
        backprop.data_ptr<float>(),
        d_grid.data_ptr<float>(),
        d_kernel.data_ptr<float>(),
        grid_size,
        k_size,
        batch,
        height,
        width,
        channels
    );

    return { d_grid, d_kernel };
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("cal_kernel_cc", &cal_kernel, "calculate kernel forward (CUDA)");
    m.def("cal_kernel_grad_cc", &cal_kernel_grad, "calculate kernel backward (CUDA)");
    m.def("kernel_filter_cc", &kernel_filter, "kernel filter forward (CUDA)");
    m.def("kernel_filter_grad_cc", &kernel_filter_grad, "kernel filter backward (CUDA)");
}