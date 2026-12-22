#pragma once

#include "encoder.h"
#include "gpu_model.h"
#include "operators.h"
#include "vulkan.h"

#include <cstdint>
#include <string>

namespace dav2 {

struct FeatureMap {
    VulkanBuffer buffer;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t channels = 0;
};

class DptHead {
public:
    DptHead(
        dav2_encoder encoder,
        VulkanContext& context,
        GpuModel& weights,
        VulkanOperators& operators,
        inferbridge::native::Precision precision,
        float metric_max_depth);

    void prepare(
        std::uint32_t patch_width,
        std::uint32_t patch_height);

    FeatureMap forward(EncoderOutput&& encoded);

private:
    enum class ConvolutionRoute { shared, native_fp16, cooperative };
    void convolve_half(
        ConvolutionRoute route,
        VulkanBuffer& output, const VulkanBuffer& input,
        const VulkanBuffer& half_weight, const VulkanBuffer& bias,
        std::uint32_t width, std::uint32_t height,
        std::uint32_t input_channels, std::uint32_t output_channels,
        std::uint32_t kernel, std::uint32_t stride,
        std::uint32_t padding, bool has_bias);
    void select_convolution_route(
        std::uint32_t patch_width,
        std::uint32_t patch_height);

    FeatureMap conv(
        const FeatureMap& input,
        const std::string& weight,
        const std::string& bias,
        std::uint32_t output_channels,
        std::uint32_t kernel,
        std::uint32_t stride,
        std::uint32_t padding,
        bool has_bias,
        std::uint32_t activation = 0,
        const VulkanBuffer* residual = nullptr);
    FeatureMap residual_unit(
        FeatureMap&& input,
        const std::string& prefix);
    FeatureMap fusion(
        FeatureMap&& path,
        FeatureMap&& skip,
        const std::string& prefix,
        std::uint32_t output_width,
        std::uint32_t output_height);

    VulkanContext& context_;
    GpuModel& weights_;
    VulkanOperators& operators_;
    std::uint32_t embedding_ = 0;
    std::uint32_t features_ = 0;
    std::uint32_t project_channels_[4]{};
    VulkanBuffer zero_bias_;
    bool convolution_route_selected_ = false;
    ConvolutionRoute convolution_route_ = ConvolutionRoute::shared;
    inferbridge::native::Precision precision_ =
        inferbridge::native::Precision::fp32;
    inferbridge::native::Precision refinement_precision_ =
        inferbridge::native::Precision::fp32;
    float metric_max_depth_ = 0.0f;
};

}  // namespace dav2
