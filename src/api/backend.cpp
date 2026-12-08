#include <torch/extension.h>
#include <torch/csrc/Generator.h>
#include "vulkan/vulkan_context.h"
#include "vulkan/memory.h"
#include "vulkan/allocator.h"
#include "vulkan/generator.h"
#include "vulkan/shader.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "torchvulkan backend";

    m.def("is_available", []() -> bool {
        try {
            return VulkanContext::Instance().getDeviceCount() > 0;
        } catch (...) {
            return false;
        }
    });

    m.def("device_count", []() -> int64_t {
        try {
            return static_cast<int64_t>(VulkanContext::Instance().getDeviceCount());
        } catch (...) {
            return 0;
        }
    });

    m.def("current_device", []() -> int64_t {
        return static_cast<int64_t>(VulkanContext::CurrentDevice());
    });

    m.def("synchronize", [](int64_t device_index) {
        VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->flush();
    }, py::call_guard<py::gil_scoped_release>());

    m.def("_default_generator", [](int64_t device_index) {
        return py::reinterpret_steal<py::object>(THPGenerator_initDefaultGenerator(VulkanGeneratorImpl::default_generator(device_index)));
    });

    m.def("_manual_seed", [](int64_t device_index, uint64_t seed) {
        VulkanGeneratorImpl::manual_seed(static_cast<c10::DeviceIndex>(device_index), seed);
    });

    m.def("_manual_seed_all", [](uint64_t seed) {
        VulkanGeneratorImpl::manual_seed_all(seed);
    });

    m.def("_is_in_bad_fork", []() -> bool {
        return VulkanContext::IsInBadFork();
    });

    m.def("empty_cache", []() {
        for (DeviceContext* device : VulkanContext::Instance().devices) 
        {
            for (MemoryUsage usage : {MemoryUsage::DEVICE_ONLY, MemoryUsage::HOST_TO_DEVICE, MemoryUsage::DEVICE_TO_HOST}) device->releaseCachedBuffers(SIZE_MAX, usage);
        }
    }, py::call_guard<py::gil_scoped_release>());

    m.def("_shutdown", []() { VulkanContext::Shutdown(); });

    m.def("_save_pipeline_caches", []() {
        if (!VulkanContext::IsInitialized() || VulkanContext::IsInBadFork()) return;
        for (DeviceContext* device : VulkanContext::Instance().devices) device->cache.savePipelineCache();
    });

    m.def("_amp_supported_dtypes", [](int64_t device_index) {
        VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        std::vector<py::object> dtypes;
        dtypes.push_back(py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject*>(torch::getTHPDtype(at::kHalf))));
        dtypes.push_back(py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject*>(torch::getTHPDtype(at::kBFloat16))));
        return dtypes;
    });

    m.def("_memory_usage", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->memoryUsage();
    });

    m.def("_memory_reserved", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->reservedBytes();
    });

    m.def("_mem_get_info", [](int64_t device_index) -> std::pair<uint64_t, uint64_t> {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        return {device->memoryFree(), device->memoryTotal()};
    });

    m.def("_memory_allocated", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->allocated_bytes.load();
    });

    m.def("_max_memory_allocated", [](int64_t device_index) -> uint64_t {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->peak_allocated_bytes.load();
    });

    m.def("_reset_peak_memory_stats", [](int64_t device_index) {
        globalVulkanAllocator.resetPeakStats(static_cast<c10::DeviceIndex>(device_index));
    });

    // Experimental: a reserved range of device addresses, as a uint8 tensor, with a pool of pool_bytes of device memory
    // allocated up front in chunk_bytes chunks. _vm_remap(range, unmap, map) returns the memory behind the (offset, size)
    // ranges in unmap to the pool and backs those in map with pool memory, in one bind; contents of unmapped bytes are
    // lost, reads of them return 0 and writes are dropped. Tensors placed in the range (storage slices) keep their addresses.
    m.def("_vm_reserve", [](int64_t device_index, int64_t nbytes, int64_t pool_bytes, int64_t chunk_bytes) -> at::Tensor {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        auto buffer = std::make_unique<VulkanBuffer>(device);
        VkResult result = buffer->createSparse(static_cast<size_t>(nbytes), static_cast<size_t>(pool_bytes), static_cast<size_t>(chunk_bytes));
        TORCH_CHECK(result == VK_SUCCESS, "torchvulkan: cannot reserve ", nbytes, " bytes of device addresses with a ", pool_bytes,
                    "-byte pool on '", device->properties.deviceName, "' (VkResult ", result, ")");
        c10::Device where(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
        VulkanBuffer* raw = buffer.release();
        auto storage = c10::make_intrusive<c10::StorageImpl>(c10::StorageImpl::use_byte_size_t(), static_cast<size_t>(nbytes),
            c10::DataPtr(raw, raw, [](void* ptr) {
                if (ptr != nullptr && !VulkanContext::IsInBadFork() && !VulkanContext::IsShutDown()) delete static_cast<VulkanBuffer*>(ptr);
            }, where), nullptr, /* resizable = */ false);
        at::Tensor tensor = at::detail::make_tensor<at::TensorImpl>(std::move(storage), c10::DispatchKey::PrivateUse1, c10::scalarTypeToTypeMeta(at::kByte));
        tensor.unsafeGetTensorImpl()->set_sizes_contiguous({nbytes});
        return tensor;
    });

    // Experimental: an ordinary device buffer of nbytes, allocated once, as a uint8 tensor that _vm_upload_async (with no
    // ranges) can upload into from the upload queue. Tensors placed in it are storage slices; they can be pointed at
    // other parts of it with set_.
    m.def("_vm_pool", [](int64_t device_index, int64_t nbytes) -> at::Tensor {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        auto buffer = std::make_unique<VulkanBuffer>(device);
        VkResult result = buffer->createPool(static_cast<size_t>(nbytes));
        TORCH_CHECK(result == VK_SUCCESS, "torchvulkan: cannot allocate a ", nbytes, "-byte pool on '", device->properties.deviceName, "' (VkResult ", result, ")");
        c10::Device where(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
        VulkanBuffer* raw = buffer.release();
        auto storage = c10::make_intrusive<c10::StorageImpl>(c10::StorageImpl::use_byte_size_t(), static_cast<size_t>(nbytes),
            c10::DataPtr(raw, raw, [](void* ptr) {
                if (ptr != nullptr && !VulkanContext::IsInBadFork() && !VulkanContext::IsShutDown()) delete static_cast<VulkanBuffer*>(ptr);
            }, where), nullptr, /* resizable = */ false);
        at::Tensor tensor = at::detail::make_tensor<at::TensorImpl>(std::move(storage), c10::DispatchKey::PrivateUse1, c10::scalarTypeToTypeMeta(at::kByte));
        tensor.unsafeGetTensorImpl()->set_sizes_contiguous({nbytes});
        return tensor;
    });

    // Experimental: nbytes of host memory allocated (and pinned) by the driver, as a CPU uint8 tensor; uploads from it
    // with _vm_upload_async need no import.
    m.def("_vm_host_buffer", [](int64_t device_index, int64_t nbytes) -> at::Tensor {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        auto buffer = std::make_unique<VulkanBuffer>(device);
        VkResult result = buffer->createHostStaging(static_cast<size_t>(nbytes));
        TORCH_CHECK(result == VK_SUCCESS, "torchvulkan: cannot allocate ", nbytes, " bytes of host memory for '", device->properties.deviceName, "' (VkResult ", result, ")");
        VulkanBuffer* raw = buffer.release();
        void* ptr = raw->data();
        {
            std::lock_guard<std::mutex> lock(device->transferMutex);
            device->hostBuffers[reinterpret_cast<uintptr_t>(ptr)] = raw;
        }
        return torch::from_blob(ptr, {nbytes}, [raw, device](void* p) {
            if (VulkanContext::IsInBadFork() || VulkanContext::IsShutDown()) return;
            {
                std::lock_guard<std::mutex> lock(device->transferMutex);
                device->hostBuffers.erase(reinterpret_cast<uintptr_t>(p));
            }
            if (device->transferTimeline != VK_NULL_HANDLE) { // an upload from it may still be running
                uint64_t value;
                { std::lock_guard<std::mutex> lock(device->transferMutex); value = device->transferSignalled; }
                VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
                wait.semaphoreCount = 1;
                wait.pSemaphores = &device->transferTimeline;
                wait.pValues = &value;
                if (value) device->device_table.vkWaitSemaphores(device->device, &wait, UINT64_MAX);
            }
            delete raw;
        }, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    });

    m.def("_vm_has_upload_queue", [](int64_t device_index) -> bool {
        return VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index))->transferQueue != VK_NULL_HANDLE;
    });

    auto sparse_of = [](const at::Tensor& range) {
        VulkanBuffer* buffer = extract_buffer(range.storage());
        TORCH_CHECK(buffer != nullptr && (buffer->sparse() || buffer->pool()), "torchvulkan: not a tensor from _vm_reserve or _vm_pool");
        return buffer;
    };

    m.def("_vm_remap", [sparse_of](const at::Tensor& range, const VulkanBuffer::Ranges& unmap, const VulkanBuffer::Ranges& map) {
        VkResult result = sparse_of(range)->remap(unmap, map);
        TORCH_CHECK(result != VK_ERROR_OUT_OF_DEVICE_MEMORY, "torchvulkan: the range's memory pool is used up");
        TORCH_CHECK(result == VK_SUCCESS, "torchvulkan: remap failed (VkResult ", result, ")");
    }, py::call_guard<py::gil_scoped_release>());

    // remap on the upload queue, then copy host (a contiguous CPU tensor, kept alive by the caller; None for none) to
    // dst_offset; returns at once with a ticket. _vm_wait(range, ticket) makes the next compute submission wait for it.
    m.def("_vm_upload_async", [sparse_of](const at::Tensor& range, const VulkanBuffer::Ranges& unmap, const VulkanBuffer::Ranges& map,
                                          const std::optional<at::Tensor>& host, int64_t dst_offset) -> int64_t {
        const void* ptr = nullptr;
        size_t bytes = 0;
        if (host.has_value()) {
            TORCH_CHECK(host->device().is_cpu() && host->is_contiguous(), "torchvulkan: host must be a contiguous CPU tensor");
            ptr = host->data_ptr();
            bytes = host->nbytes();
        }
        uint64_t ticket = 0;
        VkResult result;
        {
            py::gil_scoped_release release;
            result = sparse_of(range)->remapAndUploadAsync(unmap, map, ptr, bytes, static_cast<uint64_t>(dst_offset), &ticket);
        }
        TORCH_CHECK(result != VK_ERROR_OUT_OF_DEVICE_MEMORY, "torchvulkan: the range's memory pool is used up");
        TORCH_CHECK(result == VK_SUCCESS, "torchvulkan: async remap/upload failed (VkResult ", result, ")");
        return static_cast<int64_t>(ticket);
    });

    m.def("_vm_wait", [sparse_of](const at::Tensor& range, int64_t ticket) {
        DeviceContext* device = sparse_of(range)->owner();
        uint64_t value = static_cast<uint64_t>(ticket), current = device->computeWaitValue.load();
        while (current < value && !device->computeWaitValue.compare_exchange_weak(current, value)) {}
    });

    m.def("_vm_keep_imports", [sparse_of](const at::Tensor& range, bool keep) { sparse_of(range)->setKeepImports(keep); });

    m.def("_vm_granularity", [sparse_of](const at::Tensor& range) -> int64_t { return static_cast<int64_t>(sparse_of(range)->pageGranularity()); });
    m.def("_vm_resident", [sparse_of](const at::Tensor& range) -> int64_t { return static_cast<int64_t>(sparse_of(range)->residentBytes()); });
    m.def("_vm_pool_free", [sparse_of](const at::Tensor& range) -> int64_t { return static_cast<int64_t>(sparse_of(range)->poolFreeBytes()); });

    m.def("_record_storage_slice_deleter", [](const at::Tensor& slice) {
        storage_slice_deleter() = slice.storage().data_ptr().get_deleter();
    });

    m.def("_is_initialized", []() -> bool {
        return VulkanContext::IsInitialized();
    });

    m.def("_lazy_init", []() {
        VulkanContext::Instance();
    });

    m.def("_device_properties", [](int64_t device_index) {
        DeviceContext* device = VulkanContext::Instance().GetDeviceContext(static_cast<c10::DeviceIndex>(device_index));
        const VkPhysicalDeviceProperties& props = device->properties;
        py::dict info;
        info["name"] = std::string(props.deviceName);
        info["total_memory"] = device->memoryTotal();
        info["vendor_id"] = props.vendorID;
        info["device_id"] = props.deviceID;
        info["api_version"] = std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_PATCH(props.apiVersion));
        info["driver_version"] = props.driverVersion;
        info["subgroup_size"] = device->default_subgroup_size;
        info["has_fp64"] = device->support_float64;
        info["has_int64"] = device->support_int64;
        info["has_fp16"] = device->support_float16;
        info["has_bf16"] = device->support_bfloat16;
        info["has_int16"] = device->support_int16;
        info["has_int8"] = device->support_int8;
        return info;
    });

    m.def("_validation_error_count", []() -> uint64_t {
        return VulkanContext::ValidationErrorCount();
    });
}
