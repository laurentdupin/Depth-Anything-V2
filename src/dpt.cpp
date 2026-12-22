#include "dpt.h"
#include "inferbridge/native_harness_precision.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace dav2 {
namespace {

std::uint64_t elements(
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t channels) {
    return std::uint64_t(width) * height * channels;
}

const VulkanBuffer& weight(
    const GpuModel& model,
    const std::string& name) {
    return model.tensor(name).buffer;
}

}  // namespace

DptHead::DptHead(
    dav2_encoder encoder,
    VulkanContext& context,
    GpuModel& weights,
    VulkanOperators& operators,
    inferbridge::native::Precision precision,
    float metric_max_depth)
    : context_(context),
      weights_(weights),
      operators_(operators),
      zero_bias_(context.create_device_buffer(sizeof(float))),
      precision_(precision),
      refinement_precision_(
          precision == inferbridge::native::Precision::int8
          ? (context.compute_capabilities().fp16
              ? inferbridge::native::Precision::fp16
              : inferbridge::native::Precision::fp32)
          : precision),
      metric_max_depth_(metric_max_depth) {
    const float zero = 0.0f;
    context_.upload(zero_bias_, &zero, sizeof(zero));
    switch (encoder) {
        case DAV2_ENCODER_VITS:
            embedding_ = 384;
            features_ = 64;
            project_channels_[0] = 48;
            project_channels_[1] = 96;
            project_channels_[2] = 192;
            project_channels_[3] = 384;
            break;
        case DAV2_ENCODER_VITB:
            embedding_ = 768;
            features_ = 128;
            project_channels_[0] = 96;
            project_channels_[1] = 192;
            project_channels_[2] = 384;
            project_channels_[3] = 768;
            break;
        case DAV2_ENCODER_VITL:
            embedding_ = 1024;
            features_ = 256;
            project_channels_[0] = 256;
            project_channels_[1] = 512;
            project_channels_[2] = 1024;
            project_channels_[3] = 1024;
            break;
        default:
            throw std::invalid_argument("unsupported DPT encoder");
    }
}

void DptHead::select_convolution_route(
    std::uint32_t patch_width,
    std::uint32_t patch_height) {
    const bool half_weight =
        refinement_precision_ == inferbridge::native::Precision::fp16;
    // FP16 is the only precision with several kernels for the same layer.
    if (half_weight) {
        const VkDeviceSize refinement_bytes = elements(
            patch_width * 4, patch_height * 4, features_) * sizeof(float);
        VulkanBuffer refinement_input =
            context_.create_device_buffer(refinement_bytes);
        VulkanBuffer refinement_output =
            context_.create_device_buffer(refinement_bytes);
        const std::uint32_t full_width = patch_width * 14;
        const std::uint32_t full_height = patch_height * 14;
        VulkanBuffer full_input = context_.create_device_buffer(
            elements(full_width, full_height, features_ / 2) * sizeof(float));
        VulkanBuffer full_output = context_.create_device_buffer(
            elements(full_width, full_height, 32) * sizeof(float));
        const std::string refinement =
            "depth_head.scratch.refinenet1.resConfUnit2.conv1.";
        const std::string final_layer = "depth_head.scratch.output_conv2.0.";
        // The refinement units dominate the DPT head, while one
        // full-resolution convolution captures its different shape.
        const auto run = [&](ConvolutionRoute route) {
            const auto start = std::chrono::steady_clock::now();
            context_.batch([&] {
                constexpr std::array<std::uint32_t, 4> scale = {1, 1, 2, 4};
                constexpr std::array<std::uint32_t, 4> repetitions =
                    {4, 6, 6, 4};
                for (std::size_t level = 0; level < scale.size(); ++level) {
                    for (std::uint32_t repetition = 0;
                         repetition < repetitions[level]; ++repetition) {
                        convolve_half(
                            route, refinement_output, refinement_input,
                            weights_.tensor(refinement + "weight").half_buffer,
                            weight(weights_, refinement + "bias"),
                            std::max(1u, patch_width * scale[level] / 2),
                            std::max(1u, patch_height * scale[level] / 2),
                            features_, features_, 3, 1, 1, true);
                    }
                }
                convolve_half(
                    route, full_output, full_input,
                    weights_.tensor(final_layer + "weight").half_buffer,
                    weight(weights_, final_layer + "bias"),
                    full_width, full_height, features_ / 2, 32, 3, 1, 1,
                    true);
            });
            return std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
        };
        std::vector<ConvolutionRoute> routes{ConvolutionRoute::shared};
        if (context_.supports_float16()) {
            routes.push_back(ConvolutionRoute::native_fp16);
        }
        if (precision_ == inferbridge::native::Precision::fp16 &&
            context_.compute_capabilities().cooperative_matrix_fp16) {
            routes.push_back(ConvolutionRoute::cooperative);
        }
        double best_time = 0.0;
        for (const ConvolutionRoute route : routes) {
            run(route);
            std::array<double, 3> samples{};
            for (double& sample : samples) sample = run(route);
            std::sort(samples.begin(), samples.end());
            // Leave the shared kernels only for a clear gain.
            if (route == ConvolutionRoute::shared ||
                samples[1] < best_time * 0.95) {
                convolution_route_ = route;
                best_time = samples[1];
            }
        }
    }
    weights_.retain_dpt_precision(
        precision_, half_weight
            ? inferbridge::native::Precision::fp16
            : inferbridge::native::Precision::fp32);
    std::fprintf(stderr,
        "DAV2 convolution selection: cooperative=%u native_fp16=%u\n",
        convolution_route_ == ConvolutionRoute::cooperative ? 1u : 0u,
        convolution_route_ == ConvolutionRoute::native_fp16 ? 1u : 0u);
    convolution_route_selected_ = true;
}

void DptHead::convolve_half(
    ConvolutionRoute route,
    VulkanBuffer& output, const VulkanBuffer& input,
    const VulkanBuffer& half_weight, const VulkanBuffer& bias,
    std::uint32_t width, std::uint32_t height,
    std::uint32_t input_channels, std::uint32_t output_channels,
    std::uint32_t kernel, std::uint32_t stride,
    std::uint32_t padding, bool has_bias) {
    if (route == ConvolutionRoute::native_fp16) {
        operators_.conv2d_fp16(
            output, input, half_weight, bias, width, height, input_channels,
            output_channels, kernel, stride, padding, has_bias);
    } else {
        operators_.conv2d_cooperative(
            output, input, half_weight, bias, width, height, input_channels,
            output_channels, kernel, stride, padding, has_bias,
            route == ConvolutionRoute::cooperative);
    }
}

FeatureMap DptHead::conv(
    const FeatureMap& input,
    const std::string& weight_name,
    const std::string& bias_name,
    std::uint32_t output_channels,
    std::uint32_t kernel,
    std::uint32_t stride,
    std::uint32_t padding,
    bool has_bias,
    std::uint32_t activation,
    const VulkanBuffer* residual) {
    const std::uint32_t output_width =
        (input.width + 2 * padding - kernel) / stride + 1;
    const std::uint32_t output_height =
        (input.height + 2 * padding - kernel) / stride + 1;
    FeatureMap output{
        context_.create_device_buffer(
            elements(output_width, output_height, output_channels) *
            sizeof(float)),
        output_width,
        output_height,
        output_channels,
    };
    const GpuTensor& convolution_weight =
        weights_.tensor(weight_name);
    const VulkanBuffer& bias =
        has_bias ? weight(weights_, bias_name) : zero_bias_;
    const inferbridge::native::Precision operation_precision =
        weight_name.rfind("depth_head.resize_layers.", 0) == 0
        ? precision_ : refinement_precision_;
    // Only the shared kernels fuse activations and residuals.
    const bool fused =
        operation_precision != inferbridge::native::Precision::int8 &&
        (operation_precision == inferbridge::native::Precision::fp32 ||
         convolution_route_ == ConvolutionRoute::shared);
    const VulkanBuffer* source = &input.buffer;
    VulkanBuffer activated;
    if (!fused && (activation & ConvolutionKernels::input_relu) != 0) {
        const std::uint32_t count = static_cast<std::uint32_t>(
            elements(input.width, input.height, input.channels));
        activated = context_.create_device_buffer(
            std::uint64_t(count) * sizeof(float));
        operators_.relu(activated, input.buffer, count);
        source = &activated;
    }
    if (fused) {
        const bool half =
            operation_precision == inferbridge::native::Precision::fp16;
        operators_.conv2d(
            output.buffer, *source,
            half ? convolution_weight.half_buffer : convolution_weight.buffer,
            bias, input.width, input.height, input.channels, output_channels,
            kernel, stride, padding, has_bias, half, 1, activation, residual);
        return output;
    }
    if (operation_precision == inferbridge::native::Precision::fp16) {
        convolve_half(
            convolution_route_, output.buffer, *source,
            convolution_weight.half_buffer, bias, input.width, input.height,
            input.channels, output_channels, kernel, stride, padding,
            has_bias);
    } else {
        operators_.conv2d_int8(
            output.buffer, *source, convolution_weight.int8_buffer,
            convolution_weight.int8_scales, bias,
            input.width, input.height, input.channels, output_channels,
            kernel, stride, padding, has_bias);
    }
    const std::uint32_t count = static_cast<std::uint32_t>(
        elements(output_width, output_height, output_channels));
    if ((activation & ConvolutionKernels::output_relu) != 0) {
        operators_.relu(output.buffer, output.buffer, count);
    }
    if (residual != nullptr) {
        operators_.add(output.buffer, output.buffer, *residual, count);
    }
    return output;
}

FeatureMap DptHead::residual_unit(
    FeatureMap&& input,
    const std::string& prefix) {
    FeatureMap output = conv(
        input,
        prefix + ".conv1.weight",
        prefix + ".conv1.bias",
        input.channels,
        3,
        1,
        1,
        true,
        ConvolutionKernels::input_relu | ConvolutionKernels::output_relu);
    return conv(
        output,
        prefix + ".conv2.weight",
        prefix + ".conv2.bias",
        input.channels,
        3,
        1,
        1,
        true,
        0,
        &input.buffer);
}

FeatureMap DptHead::fusion(
    FeatureMap&& path,
    FeatureMap&& skip,
    const std::string& prefix,
    std::uint32_t output_width,
    std::uint32_t output_height) {
    if (skip.buffer.handle() != VK_NULL_HANDLE) {
        FeatureMap processed_skip =
            residual_unit(std::move(skip), prefix + ".resConfUnit1");
        const std::uint32_t count =
            static_cast<std::uint32_t>(
                elements(path.width, path.height, path.channels));
        operators_.add(
            path.buffer, path.buffer, processed_skip.buffer, count);
    }
    path = residual_unit(
        std::move(path), prefix + ".resConfUnit2");
    FeatureMap resized{
        context_.create_device_buffer(
            elements(output_width, output_height, features_) * sizeof(float)),
        output_width,
        output_height,
        features_,
    };
    operators_.bilinear_align_true(
        resized.buffer,
        path.buffer,
        path.width,
        path.height,
        output_width,
        output_height,
        features_);
    return conv(
        std::move(resized),
        prefix + ".out_conv.weight",
        prefix + ".out_conv.bias",
        features_,
        1,
        1,
        0,
        true);
}

void DptHead::prepare(
    std::uint32_t patch_width,
    std::uint32_t patch_height) {
    if (patch_width == 0 || patch_height == 0) {
        throw std::invalid_argument("DPT patch dimensions cannot be zero");
    }
    if (!convolution_route_selected_) {
        select_convolution_route(patch_width, patch_height);
    }
}

FeatureMap DptHead::forward(EncoderOutput&& encoded) {
    if (encoded.features.size() != 4 ||
        encoded.embedding != embedding_) {
        throw std::invalid_argument("invalid DPT encoder output");
    }
    prepare(encoded.patch_width, encoded.patch_height);
    FeatureMap layers[4];
    const auto run_projections = [&] {
        for (std::uint32_t index = 0; index < 4; ++index) {
            context_.batch([&] {
            FeatureMap projected{
                context_.create_device_buffer(
                    elements(
                        encoded.patch_width,
                        encoded.patch_height,
                        project_channels_[index]) *
                    sizeof(float)),
                encoded.patch_width,
                encoded.patch_height,
                project_channels_[index],
            };
            const std::string prefix =
                "depth_head.projects." + std::to_string(index);
            const GpuTensor& projection_weight =
                weights_.tensor(prefix + ".weight");
            const VulkanBuffer& projection_bias =
                weight(weights_, prefix + ".bias");
            if (precision_ == inferbridge::native::Precision::fp16 &&
                context_.supports_float16()) {
                operators_.project_tokens_fp16(
                    projected.buffer, encoded.features[index],
                    projection_weight.half_buffer, projection_bias,
                    encoded.patch_width, encoded.patch_height, embedding_,
                    project_channels_[index]);
            } else if (precision_ == inferbridge::native::Precision::int8) {
                operators_.project_tokens_int8(
                    projected.buffer, encoded.features[index],
                    projection_weight.int8_buffer,
                    projection_weight.int8_scales, projection_bias,
                    encoded.patch_width, encoded.patch_height, embedding_,
                    project_channels_[index]);
            } else {
                const bool half_weight =
                    precision_ == inferbridge::native::Precision::fp16;
                operators_.project_tokens(
                    projected.buffer, encoded.features[index],
                    half_weight ? projection_weight.half_buffer
                                : projection_weight.buffer,
                    projection_bias,
                    encoded.patch_width, encoded.patch_height, embedding_,
                    project_channels_[index], half_weight);
            }
            if (index < 2) {
                const std::uint32_t kernel = index == 0 ? 4 : 2;
                FeatureMap resized{
                    context_.create_device_buffer(
                        elements(
                            projected.width * kernel,
                            projected.height * kernel,
                            projected.channels) *
                        sizeof(float)),
                    projected.width * kernel,
                    projected.height * kernel,
                    projected.channels,
                };
                const std::string resize =
                    "depth_head.resize_layers." + std::to_string(index);
                const GpuTensor& resize_weight =
                    weights_.tensor(resize + ".weight");
                const VulkanBuffer& resize_bias =
                    weight(weights_, resize + ".bias");
                if (precision_ == inferbridge::native::Precision::int8) {
                    operators_.conv_transpose_nonoverlap_int8(
                        resized.buffer, projected.buffer,
                        resize_weight.int8_buffer,
                        resize_weight.int8_scales, resize_bias,
                        projected.width, projected.height, projected.channels,
                        projected.channels, kernel);
                } else {
                    const bool half_weight =
                        precision_ == inferbridge::native::Precision::fp16;
                    operators_.conv_transpose_nonoverlap(
                        resized.buffer, projected.buffer,
                        half_weight ? resize_weight.half_buffer
                                    : resize_weight.buffer,
                        resize_bias,
                        projected.width, projected.height, projected.channels,
                        projected.channels, kernel, half_weight);
                }
                layers[index] = std::move(resized);
            } else if (index == 2) {
                layers[index] = std::move(projected);
            } else {
                layers[index] = conv(
                    std::move(projected),
                    "depth_head.resize_layers.3.weight",
                    "depth_head.resize_layers.3.bias",
                    project_channels_[3],
                    3,
                    2,
                    1,
                    true);
            }
            });
        }
    };
    if (encoded.tokens > 2000) {
        run_projections();
    } else {
        context_.batch(run_projections);
    }

    FeatureMap refined[4];
    FeatureMap path;
    FeatureMap depth;
    const auto run_head = [&] {
    context_.batch([&] {
        for (std::uint32_t index = 0; index < 4; ++index) {
            const std::string prefix =
                "depth_head.scratch.layer" + std::to_string(index + 1) +
                "_rn.weight";
            refined[index] = conv(
                std::move(layers[index]),
                prefix,
                "",
                features_,
                3,
                1,
                1,
                false);
        }
    });

    context_.batch([&] {
        path = fusion(
            std::move(refined[3]),
            FeatureMap{},
            "depth_head.scratch.refinenet4",
            refined[2].width,
            refined[2].height);
    });
    context_.batch([&] {
        path = fusion(
            std::move(path),
            std::move(refined[2]),
            "depth_head.scratch.refinenet3",
            refined[1].width,
            refined[1].height);
    });
    context_.batch([&] {
        path = fusion(
            std::move(path),
            std::move(refined[1]),
            "depth_head.scratch.refinenet2",
            refined[0].width,
            refined[0].height);
    });
    context_.batch([&] {
        path = fusion(
            std::move(path),
            std::move(refined[0]),
            "depth_head.scratch.refinenet1",
            refined[0].width * 2,
            refined[0].height * 2);
    });

    context_.batch([&] {
        path = conv(
            std::move(path),
            "depth_head.scratch.output_conv1.weight",
            "depth_head.scratch.output_conv1.bias",
            features_ / 2,
            3,
            1,
            1,
            true);
        FeatureMap full{
            context_.create_device_buffer(
                elements(
                    encoded.patch_width * 14,
                    encoded.patch_height * 14,
                    features_ / 2) *
                sizeof(float)),
            encoded.patch_width * 14,
            encoded.patch_height * 14,
            features_ / 2,
        };
        operators_.bilinear_align_true(
            full.buffer,
            path.buffer,
            path.width,
            path.height,
            full.width,
            full.height,
            full.channels);
        full = conv(
            std::move(full),
            "depth_head.scratch.output_conv2.0.weight",
            "depth_head.scratch.output_conv2.0.bias",
            32,
            3,
            1,
            1,
            true,
            ConvolutionKernels::output_relu);
        depth = conv(
            std::move(full),
            "depth_head.scratch.output_conv2.2.weight",
            "depth_head.scratch.output_conv2.2.bias",
            1,
            1,
            1,
            0,
            true,
            metric_max_depth_ > 0.0f ? 0u : ConvolutionKernels::output_relu);
        if (metric_max_depth_ > 0.0f) {
            operators_.sigmoid_scale(
                depth.buffer, depth.buffer,
                depth.width * depth.height,
                metric_max_depth_);
        }
    });
    };
    if (encoded.tokens > 2000) {
        run_head();
    } else {
        context_.batch(run_head);
    }
    return depth;
}

}  // namespace dav2
