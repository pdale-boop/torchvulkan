#pragma once
#include <volk.h>
#include <c10/core/Storage.h>
#include <c10/core/impl/COW.h>

#include "vk_mem_alloc.h"

#include <map>
#include <memory>
#include <vector>

struct DeviceContext;

enum class MemoryUsage {
    HOST_TO_DEVICE,
    DEVICE_TO_HOST,
    DEVICE_ONLY
};

class VulkanBuffer {
public:
    explicit VulkanBuffer(DeviceContext* owner) : owner_(owner) {}
    ~VulkanBuffer();

    // delete copy constructors
    VulkanBuffer(const VulkanBuffer&) = delete;
    VulkanBuffer& operator=(const VulkanBuffer&) = delete;

    VkResult createBuffer(size_t size, MemoryUsage usage);
    VkResult importHostPointer(void* ptr, size_t count);
    // A reserved range of device addresses (a sparse buffer) plus a pool of device memory allocated once, in chunks.
    // remap() returns the chunks behind some ranges to the pool and backs other ranges with chunks from it, in one bind.
    VkResult createSparse(size_t size, size_t poolBytes, size_t chunkBytes);
    using Ranges = std::vector<std::pair<uint64_t, uint64_t>>; // (offset, size)
    VkResult remap(const Ranges& unmap, const Ranges& map);
    // the same on the device's upload queue, followed by an upload of host bytes to dstOffset (none if host is null),
    // without waiting; returns the upload queue's timeline value that marks it done. The caller makes sure no pending
    // compute still uses what it unmaps (e.g. by synchronizing first).
    VkResult remapAndUploadAsync(const Ranges& unmap, const Ranges& map, const void* host, size_t bytes, uint64_t dstOffset, uint64_t* ticket);
    bool sparse() const { return sparse_; }
    // an ordinary device buffer allocated once, which the upload queue can also write (remapAndUploadAsync without ranges)
    VkResult createPool(size_t size);
    // host-visible memory allocated by the driver, mapped, that the upload queue can read: pinned without importing
    VkResult createHostStaging(size_t size);
    bool pool() const { return pool_; }
    uint64_t pageGranularity() const { return granularity_; }
    size_t residentBytes() const;
    size_t poolFreeBytes() const { return free_.size() * chunk_; }

    void* data() { return mappedData_; }
    size_t size() const { return size_; }
    size_t requested() const { return requested_; }
    void setRequested(size_t bytes) { requested_ = bytes; }
    MemoryUsage usage() const { return usage_; }
    VkBuffer buffer() const { return buffer_; }
    uint64_t bufferAddress() const { return bufferAddress_; }
    bool deviceLocal() const { return deviceLocal_; }
    bool imported() const { return imported_; }
    uint64_t hostOffset() const { return hostOffset_; }
    DeviceContext* owner() const { return owner_; }
    bool tuning() const { return tuning_; }
    void setTuning(bool tuning) { tuning_ = tuning; }

    void invalidate();
    void flush();
    void release();

private:
    friend struct DeviceContext;
    VulkanBuffer* live_prev_ = nullptr;
    VulkanBuffer* live_next_ = nullptr;

    DeviceContext* owner_ = nullptr;
    VmaAllocation allocation_ = VK_NULL_HANDLE;
    VmaAllocationInfo allocInfo_{};
    VkBuffer buffer_ = VK_NULL_HANDLE;
    size_t size_ = 0;
    size_t requested_ = 0; // the tensor allocation's size before rounding up to a cache size
    MemoryUsage usage_ = MemoryUsage::DEVICE_ONLY;
    void* mappedData_ = nullptr;
    uint64_t bufferAddress_ = 0;
    bool deviceLocal_ = true;
    bool imported_ = false;
    bool tuning_ = false; // created while a tuner timed its candidates
    uint64_t hostOffset_ = 0;
    bool sparse_ = false;
    bool pool_ = false;
    uint64_t granularity_ = 0;
    uint64_t chunk_ = 0;
    std::vector<VmaAllocation> chunks_;
    std::vector<uint32_t> free_;
    std::map<uint64_t, std::pair<uint64_t, std::vector<uint32_t>>> pages_; // offset -> (size, chunks) of each mapped range
    std::map<const void*, std::unique_ptr<VulkanBuffer>> hostImports_; // host memory imported once, for the upload queue
    bool keepImports_ = true; // false: release each import once its upload is done
    std::vector<std::pair<uint64_t, std::unique_ptr<VulkanBuffer>>> retiredImports_; // released once the timeline passes
public:
    void setKeepImports(bool keep) { keepImports_ = keep; }
private:
    VkResult bindSparse(const VkSparseMemoryBind* binds, uint32_t count);
    VkResult planRemap(const Ranges& unmap, const Ranges& map, std::vector<VkSparseMemoryBind>& binds, size_t& unbinds);
    void waitUploads();
};

inline c10::DeleterFnPtr& storage_slice_deleter()
{
    static c10::DeleterFnPtr deleter = nullptr;
    return deleter;
}

inline bool is_storage_slice(const c10::DataPtr& ptr)
{
    return storage_slice_deleter() != nullptr && ptr.get_deleter() == storage_slice_deleter() && ptr.get_context() != nullptr;
}

inline VulkanBuffer* extract_buffer(const c10::Storage& storage)
{
    const c10::DataPtr& ptr = storage.data_ptr();
    if (is_storage_slice(ptr)) return extract_buffer(c10::Storage(c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(static_cast<c10::StorageImpl*>(ptr.get_context()))));
    return static_cast<VulkanBuffer*>(ptr.get());
}

inline uint64_t extract_buffer_offset(const c10::Storage& storage)
{
    const c10::DataPtr& ptr = storage.data_ptr();
    if (!is_storage_slice(ptr)) return 0;
    auto* parent = static_cast<c10::StorageImpl*>(ptr.get_context());
    c10::Storage parent_storage(c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(parent));
    uint64_t start = static_cast<uint64_t>(static_cast<const char*>(ptr.get()) - static_cast<const char*>(parent->data_ptr().get()));
    return extract_buffer_offset(parent_storage) + start;
}