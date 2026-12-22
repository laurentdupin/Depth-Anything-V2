#include "vulkan.h"
#include <inferbridge/native_harness_spirv_access.h>
#include "inferbridge/native_harness_vulkan_queue_priority.h"
#if defined(__linux__) && !defined(__ANDROID__)
#include <inferbridge/linux_capture_vulkan.h>
#include <linux_capture_preprocess_spv.h>
#endif

#include "inferbridge/native_harness_cooperative_matrix.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dav2 {
#include <inferbridge/vulkan/context/vulkan_context_globals.h>

#include <inferbridge/vulkan/declarations/vulkan_submission_resources.h>

#include <inferbridge/vulkan/context/vulkan_context_check.h>

VulkanSemaphore::VulkanSemaphore(VulkanSemaphore&& other) noexcept {
    *this = std::move(other);
}

#include <inferbridge/vulkan/context/vulkan_semaphore_operator_assign.h>

#include <inferbridge/vulkan/context/vulkan_semaphore_destroy_VulkanSemaphore.h>

VulkanSubmission::VulkanSubmission(VulkanSubmission&& other) noexcept {
    *this = std::move(other);
}

#include <inferbridge/vulkan/context/vulkan_submission_operator_assign.h>

#include <inferbridge/vulkan/context/vulkan_submission_destroy_VulkanSubmission.h>

#include <inferbridge/vulkan/context/vulkan_submission_ready.h>

#include <inferbridge/vulkan/context/vulkan_submission_wait.h>

VulkanBuffer::VulkanBuffer(VulkanBuffer&& other) noexcept {
    *this = std::move(other);
}

#include <inferbridge/vulkan/context/vulkan_buffer_operator_assign.h>

#include <inferbridge/vulkan/context/vulkan_buffer_destroy_VulkanBuffer.h>

VulkanImage::VulkanImage(VulkanImage&& other) noexcept {
    *this = std::move(other);
}

#include <inferbridge/vulkan/context/vulkan_image_operator_assign.h>

#include <inferbridge/vulkan/context/vulkan_image_destroy_VulkanImage.h>

VulkanPipeline::VulkanPipeline(VulkanPipeline&& other) noexcept {
    *this = std::move(other);
}

#include <inferbridge/vulkan/context/vulkan_pipeline_operator_assign.h>

#include <inferbridge/vulkan/context/vulkan_pipeline_destroy_VulkanPipeline.h>

#include <inferbridge/vulkan/context/vulkan_pipeline_set_debug_name.h>

VulkanContext::VulkanContext(
    std::uint32_t device_index,
    bool track_resource_hazards)
    : track_resource_hazards_(track_resource_hazards) {
    try {
    const VkApplicationInfo application{
        VK_STRUCTURE_TYPE_APPLICATION_INFO,
        nullptr,
        "Depth Anything V2 C",
        1,
        "DAV2",
        1,
        VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo instance_info{
        VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        nullptr,
        0,
        &application,
        0,
        nullptr,
        0,
        nullptr,
    };
    check(vkCreateInstance(&instance_info, nullptr, &instance_), "vkCreateInstance");

    std::uint32_t device_count = 0;
    check(
        vkEnumeratePhysicalDevices(instance_, &device_count, nullptr),
        "vkEnumeratePhysicalDevices");
    if (device_count == 0 || device_index >= device_count) {
        throw std::runtime_error("requested Vulkan device does not exist");
    }
    std::vector<VkPhysicalDevice> devices(device_count);
    check(
        vkEnumeratePhysicalDevices(instance_, &device_count, devices.data()),
        "vkEnumeratePhysicalDevices");
    physical_device_ = devices[device_index];

    std::uint32_t extension_count = 0;
    check(
        vkEnumerateDeviceExtensionProperties(
            physical_device_, nullptr, &extension_count, nullptr),
        "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> extensions(extension_count);
    check(
        vkEnumerateDeviceExtensionProperties(
            physical_device_, nullptr, &extension_count, extensions.data()),
        "vkEnumerateDeviceExtensionProperties");
    const bool has_cooperative_matrix = has_extension(
        extensions, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool has_cooperative_matrix2 = has_extension(
        extensions, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);

    VkPhysicalDeviceSubgroupProperties subgroup_properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 base_properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        &subgroup_properties,
    };
    vkGetPhysicalDeviceProperties2(physical_device_, &base_properties);
    const VkPhysicalDeviceProperties& properties = base_properties.properties;
    device_name_ = properties.deviceName;
    compute_capabilities_.subgroup_arithmetic =
        (subgroup_properties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
        (subgroup_properties.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    VkPhysicalDeviceShaderIntegerDotProductFeatures integer_dot_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    };
    VkPhysicalDeviceShaderFloat16Int8Features float16_int8_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        &integer_dot_features,
    };
    VkPhysicalDevice8BitStorageFeatures storage8_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
        &float16_int8_features,
    };
    VkPhysicalDevice16BitStorageFeatures storage16_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        &storage8_features,
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        &storage16_features,
    };
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cooperative2_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
        &cooperative_features,
    };
    VkPhysicalDeviceVulkanMemoryModelFeatures memory_model_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES,
        has_cooperative_matrix2
            ? static_cast<void*>(&cooperative2_features)
            : has_cooperative_matrix
            ? static_cast<void*>(&cooperative_features)
            : static_cast<void*>(&storage16_features),
    };
    VkPhysicalDeviceFeatures2 device_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        has_cooperative_matrix2
            ? static_cast<void*>(&memory_model_features)
            : has_cooperative_matrix
            ? static_cast<void*>(&memory_model_features)
            : static_cast<void*>(&storage16_features),
    };
    vkGetPhysicalDeviceFeatures2(physical_device_, &device_features);
    compute_capabilities_.fp16 =
        storage16_features.storageBuffer16BitAccess == VK_TRUE &&
        float16_int8_features.shaderFloat16 == VK_TRUE;
    VkPhysicalDeviceShaderIntegerDotProductProperties integer_dot_properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 integer_dot_properties2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        &integer_dot_properties,
    };
    vkGetPhysicalDeviceProperties2(
        physical_device_, &integer_dot_properties2);
    compute_capabilities_.packed_int8_dot =
        integer_dot_features.shaderIntegerDotProduct == VK_TRUE &&
        integer_dot_properties
            .integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
    const auto subgroup_policy = inferbridge::native_harness::query_compute_subgroup_policy(physical_device_);
    if (has_cooperative_matrix &&
        cooperative_features.cooperativeMatrix == VK_TRUE &&
        memory_model_features.vulkanMemoryModel == VK_TRUE &&
        memory_model_features.vulkanMemoryModelDeviceScope == VK_TRUE &&
        (subgroup_properties.subgroupSize == 32 || subgroup_policy.required_size_32) &&
        (subgroup_properties.supportedStages &
         VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
        compute_capabilities_.fp16) {
        const auto get_properties = reinterpret_cast<
            PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(
                instance_,
                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (get_properties != nullptr) {
            std::uint32_t count = 0;
            if (get_properties(physical_device_, &count, nullptr) ==
                VK_SUCCESS) {
                std::vector<VkCooperativeMatrixPropertiesKHR> matrices(
                    count,
                    {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                if (get_properties(
                        physical_device_, &count, matrices.data()) ==
                    VK_SUCCESS) {
                    compute_capabilities_.cooperative_matrix_fp16 =
                        std::any_of(
                            matrices.begin(), matrices.end(),
                            [](const auto& matrix) {
                                return matrix.MSize == 16 &&
                                    matrix.NSize == 16 &&
                                    matrix.KSize == 16 &&
                                    matrix.AType ==
                                        VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    matrix.BType ==
                                        VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    matrix.CType ==
                                        VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                    matrix.ResultType ==
                                        VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                    matrix.scope ==
                                        VK_SCOPE_SUBGROUP_KHR;
                            });
                }
            }
        }
    }
    if (has_cooperative_matrix2 &&
        compute_capabilities_.cooperative_matrix_fp16 &&
        cooperative2_features.cooperativeMatrixWorkgroupScope == VK_TRUE &&
        cooperative2_features.cooperativeMatrixFlexibleDimensions == VK_TRUE &&
        cooperative2_features.cooperativeMatrixTensorAddressing == VK_TRUE &&
        memory_model_features.vulkanMemoryModel == VK_TRUE &&
        memory_model_features.vulkanMemoryModelDeviceScope == VK_TRUE) {
        const auto get_flexible_properties = reinterpret_cast<
            PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
            vkGetInstanceProcAddr(
                instance_,
                "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
        if (get_flexible_properties != nullptr) {
            std::uint32_t count = 0;
            if (get_flexible_properties(physical_device_, &count, nullptr) ==
                VK_SUCCESS) {
                std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV>
                    matrices(
                        count,
                        {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV});
                if (get_flexible_properties(
                        physical_device_, &count, matrices.data()) ==
                    VK_SUCCESS) {
                    compute_capabilities_.cooperative_matrix_workgroup_nv =
                        std::any_of(
                            matrices.begin(), matrices.end(),
                            [](const auto& matrix) {
                                return matrix.scope == VK_SCOPE_WORKGROUP_KHR &&
                                    matrix.workgroupInvocations == 128 &&
                                    matrix.MGranularity != 0 &&
                                    32 % matrix.MGranularity == 0 &&
                                    matrix.NGranularity != 0 &&
                                    32 % matrix.NGranularity == 0 &&
                                    matrix.KGranularity != 0 &&
                                    16 % matrix.KGranularity == 0 &&
                                    matrix.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    matrix.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                    matrix.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                    matrix.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
                            });
                    compute_capabilities_.cooperative_matrix_workgroup_int8_nv =
                        storage8_features.storageBuffer8BitAccess == VK_TRUE &&
                        float16_int8_features.shaderInt8 == VK_TRUE &&
                        std::any_of(
                            matrices.begin(), matrices.end(),
                            [](const auto& matrix) {
                                return matrix.scope == VK_SCOPE_WORKGROUP_KHR &&
                                    matrix.workgroupInvocations == 128 &&
                                    matrix.MGranularity != 0 &&
                                    32 % matrix.MGranularity == 0 &&
                                    matrix.NGranularity != 0 &&
                                    32 % matrix.NGranularity == 0 &&
                                    matrix.KGranularity != 0 &&
                                    32 % matrix.KGranularity == 0 &&
                                    matrix.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                    matrix.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                    matrix.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                    matrix.ResultType == VK_COMPONENT_TYPE_SINT32_KHR;
                            });
                    const bool has_fp16_accumulator = std::any_of(
                        matrices.begin(), matrices.end(),
                        [](const auto& matrix) {
                            return matrix.scope == VK_SCOPE_WORKGROUP_KHR &&
                                matrix.workgroupInvocations == 128 &&
                                matrix.MGranularity != 0 &&
                                32 % matrix.MGranularity == 0 &&
                                matrix.NGranularity != 0 &&
                                32 % matrix.NGranularity == 0 &&
                                matrix.KGranularity != 0 &&
                                16 % matrix.KGranularity == 0 &&
                                matrix.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                matrix.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR;
                        });
                    compute_capabilities_
                        .cooperative_matrix_workgroup_epilogue_nv =
                            compute_capabilities_
                                .cooperative_matrix_workgroup_nv &&
                            has_fp16_accumulator &&
                            cooperative2_features
                                    .cooperativeMatrixConversions == VK_TRUE &&
                            cooperative2_features
                                    .cooperativeMatrixPerElementOperations ==
                                VK_TRUE;
                    compute_capabilities_.cooperative_matrix_workgroup_int8_nv =
                        compute_capabilities_.cooperative_matrix_workgroup_int8_nv &&
                        cooperative2_features.cooperativeMatrixConversions == VK_TRUE &&
                        cooperative2_features.cooperativeMatrixPerElementOperations ==
                            VK_TRUE;
                }
            }
        }
    }
    const auto cooperative_matrix_path =
        inferbridge::native::requested_cooperative_matrix_path();
    if (!inferbridge::native::cooperative_matrix_khr_allowed(
            cooperative_matrix_path)) {
        compute_capabilities_.cooperative_matrix_fp16 = false;
        compute_capabilities_.cooperative_matrix_workgroup_nv = false;
        compute_capabilities_.cooperative_matrix_workgroup_int8_nv = false;
        compute_capabilities_.cooperative_matrix_workgroup_epilogue_nv = false;
    } else if (!inferbridge::native::cooperative_matrix2_nv_allowed(
                   cooperative_matrix_path)) {
        compute_capabilities_.cooperative_matrix_workgroup_nv = false;
        compute_capabilities_.cooperative_matrix_workgroup_int8_nv = false;
        compute_capabilities_.cooperative_matrix_workgroup_epilogue_nv = false;
    }
    // Retain the DA V2-specific switches for existing diagnostics and scripts.
    if (const char* disabled =
            std::getenv("DAV2_DISABLE_COOPERATIVE_MATRIX")) {
        if (disabled[0] != '\0' && disabled[0] != '0') {
            compute_capabilities_.cooperative_matrix_fp16 = false;
            compute_capabilities_.cooperative_matrix_workgroup_nv = false;
            compute_capabilities_.cooperative_matrix_workgroup_int8_nv = false;
            compute_capabilities_.cooperative_matrix_workgroup_epilogue_nv = false;
        }
    }
    if (const char* disabled =
            std::getenv("DAV2_DISABLE_COOPERATIVE_MATRIX2")) {
        if (disabled[0] != '\0' && disabled[0] != '0') {
            compute_capabilities_.cooperative_matrix_workgroup_nv = false;
            compute_capabilities_.cooperative_matrix_workgroup_int8_nv = false;
            compute_capabilities_.cooperative_matrix_workgroup_epilogue_nv =
                false;
        }
    }
#if defined(_WIN32)
    VkPhysicalDeviceIDProperties identity{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 properties2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        &identity,
    };
    vkGetPhysicalDeviceProperties2(physical_device_, &properties2);
    if (identity.deviceLUIDValid) {
        static_assert(VK_LUID_SIZE == sizeof(adapter_luid_));
        std::memcpy(
            &adapter_luid_, identity.deviceLUID, VK_LUID_SIZE);
    }
#endif
    vkGetPhysicalDeviceMemoryProperties(
        physical_device_, &memory_properties_);

    std::vector<const char*> enabled_extensions;
#if defined(__linux__) && !defined(__ANDROID__)
    linux_dma_buf_enabled_ = inferbridge::linux_capture::enable_extensions(
        extensions, enabled_extensions);
#endif
    if (compute_capabilities_.cooperative_matrix_fp16) {
        enabled_extensions.push_back(
            VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    if (compute_capabilities_.cooperative_matrix_workgroup_nv ||
        compute_capabilities_.cooperative_matrix_workgroup_int8_nv) {
        enabled_extensions.push_back(
            VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
    }
#if defined(_WIN32)
    const bool has_external_memory_win32 = has_extension(
        extensions, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    const bool has_external_semaphore_win32 = has_extension(
        extensions, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
    if (has_external_memory_win32) {
        const VkPhysicalDeviceExternalBufferInfo external_buffer{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
            nullptr,
            0,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
        };
        VkExternalBufferProperties external_properties{
            VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
        };
        vkGetPhysicalDeviceExternalBufferProperties(
            physical_device_,
            &external_buffer,
            &external_properties);
        external_capabilities_.d3d12_resource_import =
            (external_properties.externalMemoryProperties
                 .externalMemoryFeatures &
             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
        const auto image_importable =
            [&](VkFormat format, VkImageUsageFlags usage) {
                const VkPhysicalDeviceExternalImageFormatInfo external{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
                    nullptr,
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
                };
                const VkPhysicalDeviceImageFormatInfo2 image_info{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
                    &external,
                    format,
                    VK_IMAGE_TYPE_2D,
                    VK_IMAGE_TILING_OPTIMAL,
                    usage,
                    0,
                };
                VkExternalImageFormatProperties external_properties{
                    VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
                };
                VkImageFormatProperties2 image_properties{
                    VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
                    &external_properties,
                };
                const VkResult queried =
                    vkGetPhysicalDeviceImageFormatProperties2(
                        physical_device_,
                        &image_info,
                        &image_properties);
                return queried == VK_SUCCESS &&
                    (external_properties.externalMemoryProperties
                         .externalMemoryFeatures &
                     VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
            };
        external_capabilities_
            .d3d12_bgra8_sampled_image_import =
            image_importable(
                VK_FORMAT_B8G8R8A8_UNORM,
                VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        external_capabilities_
            .d3d12_rgba8_sampled_image_import =
            image_importable(
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        external_capabilities_
            .d3d12_r32_storage_image_import =
            image_importable(
                VK_FORMAT_R32_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        enabled_extensions.push_back(
            VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    }
    if (has_external_semaphore_win32) {
        const VkPhysicalDeviceExternalSemaphoreInfo external_semaphore{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
            nullptr,
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT,
        };
        VkExternalSemaphoreProperties semaphore_properties{
            VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES,
        };
        vkGetPhysicalDeviceExternalSemaphoreProperties(
            physical_device_,
            &external_semaphore,
            &semaphore_properties);
        external_capabilities_.d3d12_fence_import =
            (semaphore_properties.externalSemaphoreFeatures &
             VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0;
        enabled_extensions.push_back(
            VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
    }
#else
    (void)extensions;
#endif

    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(
        physical_device_, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(
        physical_device_, &family_count, families.data());
    auto family = inferbridge::native_harness::select_inference_queue_family(families, true);
    if (family == families.end()) {
        throw std::runtime_error("Vulkan device has no compute queue");
    }
    queue_family_ = static_cast<std::uint32_t>(
        std::distance(families.begin(), family));
    const char* profile_environment =
        std::getenv("DAV2_VULKAN_PROFILE");
    profile_dispatches_ =
        profile_environment != nullptr &&
        profile_environment[0] != '\0' &&
        profile_environment[0] != '0' &&
        family->timestampValidBits != 0;
    configure_batch_profile("DAV2_VULKAN_PROFILE");
    sequence_timestamps_supported_ = family->timestampValidBits != 0;
    timestamp_period_ns_ = properties.limits.timestampPeriod;
    max_uniform_buffer_range_ = properties.limits.maxUniformBufferRange;

    // Inference is throughput work. Keep room for latency-sensitive rendering
    // when this independent Vulkan device shares a physical Android GPU with
    // Godot and the OpenXR compositor.
#if defined(__ANDROID__)
    constexpr float priority = 0.25f;
#else
    constexpr float priority = 1.0f;
#endif
    const VkDeviceQueueCreateInfo queue_info{
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        nullptr,
        0,
        queue_family_,
        1,
        &priority,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures enabled_integer_dot{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        nullptr,
        compute_capabilities_.packed_int8_dot ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceShaderFloat16Int8Features enabled_float16_int8{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        compute_capabilities_.packed_int8_dot
            ? &enabled_integer_dot : nullptr,
        compute_capabilities_.fp16 ? VK_TRUE : VK_FALSE,
        compute_capabilities_.cooperative_matrix_workgroup_int8_nv
            ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDevice8BitStorageFeatures enabled_storage8{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
        &enabled_float16_int8,
        compute_capabilities_.cooperative_matrix_workgroup_int8_nv
            ? VK_TRUE : VK_FALSE,
        VK_FALSE,
        VK_FALSE,
    };
    VkPhysicalDevice16BitStorageFeatures enabled_storage16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        (compute_capabilities_.fp16 ||
         compute_capabilities_.packed_int8_dot ||
         compute_capabilities_.cooperative_matrix_workgroup_int8_nv)
            ? &enabled_storage8 : nullptr,
        compute_capabilities_.fp16 ? VK_TRUE : VK_FALSE,
        VK_FALSE,
        VK_FALSE,
        VK_FALSE,
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enabled_cooperative{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        (compute_capabilities_.fp16 ||
         compute_capabilities_.cooperative_matrix_workgroup_int8_nv)
            ? static_cast<void*>(&enabled_storage16)
            : compute_capabilities_.packed_int8_dot
            ? static_cast<void*>(&enabled_float16_int8)
            : nullptr,
        compute_capabilities_.cooperative_matrix_fp16 ? VK_TRUE : VK_FALSE,
        VK_FALSE,
    };
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV enabled_cooperative2{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
        &enabled_cooperative,
        VK_TRUE,
        VK_TRUE,
        VK_FALSE,
        compute_capabilities_.cooperative_matrix_workgroup_epilogue_nv
            ? VK_TRUE : VK_FALSE,
        compute_capabilities_.cooperative_matrix_workgroup_epilogue_nv
            ? VK_TRUE : VK_FALSE,
        VK_TRUE,
        VK_FALSE,
    };
    VkPhysicalDeviceVulkanMemoryModelFeatures enabled_memory_model{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES,
        compute_capabilities_.cooperative_matrix_workgroup_nv
            ? static_cast<void*>(&enabled_cooperative2)
            : static_cast<void*>(&enabled_cooperative),
        VK_TRUE,
        VK_TRUE,
        VK_FALSE,
    };
    const void* enabled_feature_chain = compute_capabilities_.fp16
        ? (compute_capabilities_.cooperative_matrix_workgroup_nv
            ? static_cast<const void*>(&enabled_memory_model)
            : compute_capabilities_.cooperative_matrix_fp16
            ? static_cast<const void*>(&enabled_memory_model)
            : static_cast<const void*>(&enabled_storage16))
        : (compute_capabilities_.packed_int8_dot ||
           compute_capabilities_.cooperative_matrix_workgroup_int8_nv)
        ? static_cast<const void*>(&enabled_storage8)
        : nullptr;
    VkPhysicalDeviceSubgroupSizeControlFeatures enabled_subgroup_control{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
        const_cast<void*>(enabled_feature_chain),
        VK_TRUE,
        VK_FALSE,
    };
    const bool require_subgroup_control = compute_capabilities_.cooperative_matrix_fp16 &&
        subgroup_properties.subgroupSize != 32 && subgroup_policy.required_size_32;
    required_cooperative_subgroup_size_ = require_subgroup_control ? 32u : 0u;
    const VkDeviceCreateInfo device_info{
        VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        require_subgroup_control ? &enabled_subgroup_control : enabled_feature_chain,
        0,
        1,
        &queue_info,
        0,
        nullptr,
        static_cast<std::uint32_t>(enabled_extensions.size()),
        enabled_extensions.data(),
        nullptr,
    };
    check(
        inferbridge::native_harness::create_inference_vulkan_device(physical_device_, &device_info, nullptr, &device_),
        "vkCreateDevice");
    std::fprintf(stderr, "InferBridge Vulkan compute: fp16=%u cooperative_matrix=%u subgroup=%u required_cooperative_subgroup=%u\n",
        compute_capabilities_.fp16 ? 1u : 0u, compute_capabilities_.cooperative_matrix_fp16 ? 1u : 0u,
        subgroup_properties.subgroupSize, require_subgroup_control ? 32u : 0u);
#if defined(_WIN32)
    get_memory_win32_handle_properties_ =
        reinterpret_cast<
            PFN_vkGetMemoryWin32HandlePropertiesKHR>(
            vkGetDeviceProcAddr(
                device_,
                "vkGetMemoryWin32HandlePropertiesKHR"));
    import_semaphore_win32_handle_ =
        reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(
            vkGetDeviceProcAddr(
                device_,
                "vkImportSemaphoreWin32HandleKHR"));
    external_capabilities_.d3d12_resource_import =
        external_capabilities_.d3d12_resource_import &&
        get_memory_win32_handle_properties_ != nullptr;
    external_capabilities_.d3d12_fence_import =
        external_capabilities_.d3d12_fence_import &&
        import_semaphore_win32_handle_ != nullptr;
#endif
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    const VkCommandPoolCreateInfo command_pool_info{
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        nullptr,
        VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queue_family_,
    };
    check(
        vkCreateCommandPool(
            device_, &command_pool_info, nullptr, &command_pool_),
        "vkCreateCommandPool");

    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16384},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
    };
    const VkDescriptorPoolCreateInfo descriptor_pool_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        4096,
        static_cast<std::uint32_t>(std::size(pool_sizes)),
        pool_sizes,
    };
    check(
        vkCreateDescriptorPool(
            device_, &descriptor_pool_info, nullptr, &descriptor_pool_),
        "vkCreateDescriptorPool");
    if (profile_dispatches_) {
        const VkQueryPoolCreateInfo query_pool_info{
            VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            nullptr,
            0,
            VK_QUERY_TYPE_TIMESTAMP,
            2,
            0,
        };
        check(
            vkCreateQueryPool(
                device_,
                &query_pool_info,
                nullptr,
                &profile_query_pool_),
            "vkCreateQueryPool");
    }
    } catch (...) {
        release();
        throw;
    }
}

#include <inferbridge/vulkan/context/vulkan_context_destroy_VulkanContext.h>

#include <inferbridge/vulkan/context/vulkan_context_release.h>

#include <inferbridge/vulkan/context/vulkan_context_record_profile.h>

#include <inferbridge/vulkan/context/vulkan_context_print_profile.h>

#include <inferbridge/vulkan/context/vulkan_context_batch_profile.h>

#include <inferbridge/vulkan/context/vulkan_context_find_memory_type.h>

#include <inferbridge/vulkan/context/vulkan_context_create_buffer.h>

#include <inferbridge/vulkan/context/vulkan_context_create_device_buffer.h>

#if defined(_WIN32)
#include <inferbridge/vulkan/context/vulkan_context_import_d3d12_buffer.h>

#include <inferbridge/vulkan/context/vulkan_context_import_d3d12_image.h>

#include <inferbridge/vulkan/context/vulkan_context_import_d3d12_fence.h>

#endif

#include <inferbridge/vulkan/context/vulkan_context_create_host_buffer.h>

#include <inferbridge/vulkan/context/vulkan_context_write_host.h>

#include <inferbridge/vulkan/context/vulkan_context_begin_commands.h>

#include <inferbridge/vulkan/context/vulkan_context_end_commands.h>

#include <inferbridge/vulkan/context/vulkan_context_submit_commands.h>

#include <inferbridge/vulkan/context/vulkan_context_begin_batch.h>

#include <inferbridge/vulkan/context/vulkan_context_sequence.h>

#include <inferbridge/vulkan/context/vulkan_context_release_batch_resources.h>

#include <inferbridge/vulkan/context/vulkan_context_end_batch_async.h>

#include <inferbridge/vulkan/context/vulkan_context_end_batch.h>

#include <inferbridge/vulkan/context/vulkan_context_cancel_batch.h>

#include <inferbridge/vulkan/context/vulkan_context_copy_buffer_raw.h>

#include <inferbridge/vulkan/context/vulkan_context_upload.h>

#include <inferbridge/vulkan/context/vulkan_context_download.h>

#include <inferbridge/vulkan/context/vulkan_context_transfer_counters.h>

#include <inferbridge/vulkan/context/vulkan_context_acquire_external_buffer.h>

#include <inferbridge/vulkan/context/vulkan_context_release_external_buffer.h>

#include <inferbridge/linux_capture_vulkan_context.inl>

#include <inferbridge/vulkan/context/vulkan_context_acquire_external_image.h>

#include <inferbridge/vulkan/context/vulkan_context_release_external_image.h>

#include <inferbridge/vulkan/context/vulkan_context_create_pipeline.h>

#include <inferbridge/vulkan/context/vulkan_context_dispatch.h>

#include <inferbridge/vulkan/context/vulkan_context_dispatch_image_to_buffer.h>

#include <inferbridge/vulkan/context/vulkan_context_dispatch_buffer_to_image.h>

#include <inferbridge/vulkan/context/vulkan_context_dispatch_resources.h>

#include <inferbridge/vulkan/context/vulkan_context_destroy_buffer.h>

#include <inferbridge/vulkan/context/vulkan_context_destroy_image.h>

#include <inferbridge/vulkan/context/vulkan_context_destroy_submission.h>

#include <inferbridge/vulkan/context/vulkan_context_release_submission_resources.h>

#include <inferbridge/vulkan/context/vulkan_context_destroy_semaphore.h>

#include <inferbridge/vulkan/context/vulkan_context_recycle_or_destroy.h>

#include <inferbridge/vulkan/context/vulkan_context_discard.h>

#include <inferbridge/vulkan/context/vulkan_context_destroy_pipeline.h>

}  // namespace dav2
