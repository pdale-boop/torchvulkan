#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#include "memory.h"
#include "device_context.h"

#include <algorithm>

VkResult VulkanBuffer::createBuffer(size_t size, MemoryUsage usage)
{
    size_ = size;
    usage_ = usage;
    VkBufferCreateInfo bufferInfo = {};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = (size + 127) & ~127; // pad to 128 bytes for safety
    bufferInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |   // allow buffer device address support
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |   // allow copy from this buffer
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;    // allow copy to this buffer

    if (usage == MemoryUsage::DEVICE_ONLY) {
        bufferInfo.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; // allow shader read/write this buffer
    }

    VmaAllocationCreateInfo allocInfo = {};

    switch (usage)
    {
        case MemoryUsage::DEVICE_ONLY:
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            break;

        case MemoryUsage::HOST_TO_DEVICE:
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;

        case MemoryUsage::DEVICE_TO_HOST:
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
    }

    VkResult result = vmaCreateBuffer(owner_->allocator, &bufferInfo, &allocInfo, &buffer_, &allocation_, &allocInfo_);
    if (result != VK_SUCCESS) return result;

    // unified memory reports every heap as device-local, so only a discrete GPU's spill into host memory clears this
    VkMemoryPropertyFlags memoryFlags = 0;
    vmaGetAllocationMemoryProperties(owner_->allocator, allocation_, &memoryFlags);
    deviceLocal_ = (memoryFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

    if (usage != MemoryUsage::DEVICE_ONLY) mappedData_ = allocInfo_.pMappedData;

    // The device address is fixed for the buffer's lifetime, so query it once, here.
    VkBufferDeviceAddressInfo bdaInfo{};
    bdaInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdaInfo.buffer = buffer_;
    bufferAddress_ = owner_->device_table.vkGetBufferDeviceAddress(owner_->device, &bdaInfo);

    owner_->trackBuffer(this);
    return result;
}

VkResult VulkanBuffer::createSparse(size_t size, size_t poolBytes, size_t chunkBytes)
{
    if (!owner_->support_sparse) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t families[2] = {owner_->computeQueueFamily, owner_->transferQueueFamily};
    if (owner_->transferQueue != VK_NULL_HANDLE && owner_->transferQueueFamily != owner_->computeQueueFamily) {
        bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT; // compute and the upload queue use it without ownership transfers
        bufferInfo.queueFamilyIndexCount = 2;
        bufferInfo.pQueueFamilyIndices = families;
    }
    VkResult result = owner_->device_table.vkCreateBuffer(owner_->device, &bufferInfo, nullptr, &buffer_);
    if (result != VK_SUCCESS) { buffer_ = VK_NULL_HANDLE; return result; }
    VkMemoryRequirements requirements{};
    owner_->device_table.vkGetBufferMemoryRequirements(owner_->device, buffer_, &requirements);
    granularity_ = requirements.alignment;
    size_ = size;
    usage_ = MemoryUsage::DEVICE_ONLY;
    sparse_ = true;
    VkBufferDeviceAddressInfo bdaInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdaInfo.buffer = buffer_;
    bufferAddress_ = owner_->device_table.vkGetBufferDeviceAddress(owner_->device, &bdaInfo);

    // the pool: all of it now, so nothing is allocated or freed while the range is in use
    chunk_ = (chunkBytes + granularity_ - 1) / granularity_ * granularity_;
    VkMemoryRequirements chunkRequirements{chunk_, granularity_, requirements.memoryTypeBits};
    VmaAllocationCreateInfo create{};
    create.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    create.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    for (size_t i = 0; i < poolBytes / chunk_; i++) {
        VmaAllocation allocation;
        result = vmaAllocateMemory(owner_->allocator, &chunkRequirements, &create, &allocation, nullptr);
        if (result != VK_SUCCESS) { release(); return result; }
        free_.push_back(static_cast<uint32_t>(chunks_.size()));
        chunks_.push_back(allocation);
    }
    std::reverse(free_.begin(), free_.end());
    return VK_SUCCESS;
}

VkResult VulkanBuffer::createPool(size_t size)
{
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t families[2] = {owner_->computeQueueFamily, owner_->transferQueueFamily};
    if (owner_->transferQueue != VK_NULL_HANDLE && owner_->transferQueueFamily != owner_->computeQueueFamily) {
        bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bufferInfo.queueFamilyIndexCount = 2;
        bufferInfo.pQueueFamilyIndices = families;
    }
    VmaAllocationCreateInfo create{};
    create.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    create.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    create.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkResult result = vmaCreateBuffer(owner_->allocator, &bufferInfo, &create, &buffer_, &allocation_, &allocInfo_);
    if (result != VK_SUCCESS) { buffer_ = VK_NULL_HANDLE; allocation_ = VK_NULL_HANDLE; return result; }
    size_ = size;
    usage_ = MemoryUsage::DEVICE_ONLY;
    pool_ = true;
    VkBufferDeviceAddressInfo bdaInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdaInfo.buffer = buffer_;
    bufferAddress_ = owner_->device_table.vkGetBufferDeviceAddress(owner_->device, &bdaInfo);
    return VK_SUCCESS;
}

VkResult VulkanBuffer::createHostStaging(size_t size)
{
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t families[2] = {owner_->computeQueueFamily, owner_->transferQueueFamily};
    if (owner_->transferQueue != VK_NULL_HANDLE && owner_->transferQueueFamily != owner_->computeQueueFamily) {
        bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bufferInfo.queueFamilyIndexCount = 2;
        bufferInfo.pQueueFamilyIndices = families;
    }
    VmaAllocationCreateInfo create{};
    create.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    create.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    VkResult result = vmaCreateBuffer(owner_->allocator, &bufferInfo, &create, &buffer_, &allocation_, &allocInfo_);
    if (result != VK_SUCCESS) { buffer_ = VK_NULL_HANDLE; allocation_ = VK_NULL_HANDLE; return result; }
    size_ = size;
    usage_ = MemoryUsage::HOST_TO_DEVICE;
    mappedData_ = allocInfo_.pMappedData;
    deviceLocal_ = false;
    pool_ = true; // not tracked or cached, like a pool
    return VK_SUCCESS;
}

VkResult VulkanBuffer::bindSparse(const VkSparseMemoryBind* binds, uint32_t count)
{
    // pending work may use the old mapping: finish it, then bind on the same queue and wait
    owner_->flush();
    VkSparseBufferMemoryBindInfo bufferBind{buffer_, count, binds};
    VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    info.bufferBindCount = 1;
    info.pBufferBinds = &bufferBind;
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VkResult result = owner_->device_table.vkCreateFence(owner_->device, &fenceInfo, nullptr, &fence);
    if (result != VK_SUCCESS) return result;
    result = owner_->device_table.vkQueueBindSparse(owner_->computeQueue, 1, &info, fence);
    if (result == VK_SUCCESS) result = owner_->device_table.vkWaitForFences(owner_->device, 1, &fence, VK_TRUE, UINT64_MAX);
    owner_->device_table.vkDestroyFence(owner_->device, fence, nullptr);
    return result;
}

VkResult VulkanBuffer::planRemap(const Ranges& unmap, const Ranges& map, std::vector<VkSparseMemoryBind>& binds, size_t& unbinds)
{
    // updates the bookkeeping and fills binds: the unmaps first (unbinds of them), then the maps
    if (!sparse_) return VK_ERROR_VALIDATION_FAILED_EXT;
    std::vector<uint32_t> released;
    for (const auto& [offset, size] : unmap) {
        for (auto it = pages_.lower_bound(offset); it != pages_.end() && it->first < offset + size;) {
            for (size_t i = 0; i < it->second.second.size(); i++) {
                const uint64_t at = i * chunk_;
                binds.push_back({it->first + at, std::min(chunk_, it->second.first - at), VK_NULL_HANDLE, 0, 0});
                released.push_back(it->second.second[i]);
            }
            it = pages_.erase(it);
        }
    }
    free_.insert(free_.end(), released.begin(), released.end());
    unbinds = binds.size();
    std::vector<std::pair<uint64_t, std::vector<uint32_t>>> added;
    auto fail = [&](VkResult error) {
        // drop the maps made so far, keep the unmaps: their chunks are already back in the pool
        for (auto& a : added) { pages_.erase(a.first); free_.insert(free_.end(), a.second.begin(), a.second.end()); }
        binds.resize(unbinds);
        return error;
    };
    for (auto [offset, size] : map) {
        size = (size + granularity_ - 1) / granularity_ * granularity_;
        auto next = pages_.lower_bound(offset);
        const bool overlaps = (next != pages_.end() && next->first < offset + size) ||
                              (next != pages_.begin() && std::prev(next)->first + std::prev(next)->second.first > offset);
        if (offset % granularity_ || size == 0 || offset + size > size_ || overlaps) return fail(VK_ERROR_VALIDATION_FAILED_EXT);
        const size_t need = (size + chunk_ - 1) / chunk_;
        if (need > free_.size()) return fail(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        std::vector<uint32_t> taken(free_.end() - need, free_.end());
        free_.resize(free_.size() - need);
        for (size_t i = 0; i < need; i++) {
            VmaAllocationInfo info;
            vmaGetAllocationInfo(owner_->allocator, chunks_[taken[i]], &info);
            const uint64_t at = i * chunk_;
            binds.push_back({offset + at, std::min(chunk_, size - at), info.deviceMemory, info.offset, 0});
        }
        pages_[offset] = {size, taken};
        added.push_back({offset, taken});
    }
    return VK_SUCCESS;
}

VkResult VulkanBuffer::remap(const Ranges& unmap, const Ranges& map)
{
    std::vector<VkSparseMemoryBind> binds;
    size_t unbinds = 0;
    VkResult planned = planRemap(unmap, map, binds, unbinds);
    waitUploads(); // nothing in flight on the upload queue may touch these chunks
    // binds in one call aren't applied in a guaranteed order: unmaps go first, alone, when there are both
    if (unbinds > 0 && binds.size() > unbinds) {
        VkResult result = bindSparse(binds.data(), static_cast<uint32_t>(unbinds));
        if (result != VK_SUCCESS) return result;
        result = bindSparse(binds.data() + unbinds, static_cast<uint32_t>(binds.size() - unbinds));
        return result != VK_SUCCESS ? result : planned;
    }
    if (!binds.empty()) {
        VkResult result = bindSparse(binds.data(), static_cast<uint32_t>(binds.size()));
        if (result != VK_SUCCESS) return result;
    }
    return planned;
}

void VulkanBuffer::waitUploads()
{
    if (owner_->transferTimeline == VK_NULL_HANDLE) return;
    uint64_t value;
    {
        std::lock_guard<std::mutex> lock(owner_->transferMutex);
        value = owner_->transferSignalled;
    }
    if (value == 0) return;
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &owner_->transferTimeline;
    wait.pValues = &value;
    owner_->device_table.vkWaitSemaphores(owner_->device, &wait, UINT64_MAX);
}

VkResult VulkanBuffer::remapAndUploadAsync(const Ranges& unmap, const Ranges& map, const void* host, size_t bytes, uint64_t dstOffset, uint64_t* ticket)
{
    DeviceContext* d = owner_;
    if (d->transferQueue == VK_NULL_HANDLE) return VK_ERROR_FEATURE_NOT_PRESENT;
    VulkanBuffer* staging = nullptr;
    uint64_t srcOffset = 0;
    if (host != nullptr) {
        // a driver-allocated host buffer needs no import
        std::lock_guard<std::mutex> lock(d->transferMutex);
        auto it = d->hostBuffers.upper_bound(reinterpret_cast<uintptr_t>(host));
        if (it != d->hostBuffers.begin()) {
            --it;
            const uintptr_t at = reinterpret_cast<uintptr_t>(host) - it->first;
            if (at + bytes <= it->second->size()) { staging = it->second; srcOffset = at; }
        }
    }
    if (host != nullptr && staging == nullptr) {
        auto found = hostImports_.find(host);
        if (found == hostImports_.end() || found->second->size() < bytes + found->second->hostOffset()) {
            auto imported = std::make_unique<VulkanBuffer>(d);
            VkResult result = imported->importHostPointer(const_cast<void*>(host), bytes);
            if (result != VK_SUCCESS) return result;
            found = hostImports_.insert_or_assign(host, std::move(imported)).first;
        }
        staging = found->second.get();
        srcOffset = staging->hostOffset();
    }
    std::vector<VkSparseMemoryBind> binds;
    size_t unbinds = 0;
    VkResult result = VK_SUCCESS;
    if (sparse_) {
        result = planRemap(unmap, map, binds, unbinds);
        if (result != VK_SUCCESS && binds.empty()) return result;
    } else if (!pool_ || !unmap.empty() || !map.empty()) {
        return VK_ERROR_VALIDATION_FAILED_EXT; // a pool has nothing to map
    }

    std::lock_guard<std::mutex> lock(d->transferMutex);
    // free the command buffers the timeline has passed
    uint64_t reached = 0;
    d->device_table.vkGetSemaphoreCounterValue(d->device, d->transferTimeline, &reached);
    for (auto it = retiredImports_.begin(); it != retiredImports_.end();) {
        if (it->first <= reached) it = retiredImports_.erase(it);
        else ++it;
    }
    auto& commands = d->transferCommands;
    for (auto it = commands.begin(); it != commands.end();) {
        if (it->first <= reached) { d->device_table.vkFreeCommandBuffers(d->device, d->transferPool, 1, &it->second); it = commands.erase(it); }
        else ++it;
    }
    // each step waits for the previous value on the timeline and signals the next one
    auto bindStep = [&](const VkSparseMemoryBind* b, uint32_t n) {
        const uint64_t wait = d->transferSignalled, signal = wait + 1;
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = wait ? 1 : 0;
        timeline.pWaitSemaphoreValues = &wait;
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &signal;
        VkSparseBufferMemoryBindInfo bufferBind{buffer_, n, b};
        VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        info.pNext = &timeline;
        info.waitSemaphoreCount = wait ? 1 : 0;
        info.pWaitSemaphores = &d->transferTimeline;
        info.signalSemaphoreCount = 1;
        info.pSignalSemaphores = &d->transferTimeline;
        info.bufferBindCount = 1;
        info.pBufferBinds = &bufferBind;
        VkResult r = d->device_table.vkQueueBindSparse(d->transferQueue, 1, &info, VK_NULL_HANDLE);
        if (r == VK_SUCCESS) d->transferSignalled = signal;
        return r;
    };
    if (unbinds > 0 && (result = bindStep(binds.data(), static_cast<uint32_t>(unbinds))) != VK_SUCCESS) return result;
    if (binds.size() > unbinds && (result = bindStep(binds.data() + unbinds, static_cast<uint32_t>(binds.size() - unbinds))) != VK_SUCCESS) return result;
    if (staging != nullptr) {
        VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocInfo.commandPool = d->transferPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd;
        if ((result = d->device_table.vkAllocateCommandBuffers(d->device, &allocInfo, &cmd)) != VK_SUCCESS) return result;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        d->device_table.vkBeginCommandBuffer(cmd, &begin);
        VkBufferCopy region{srcOffset, dstOffset, bytes};
        d->device_table.vkCmdCopyBuffer(cmd, staging->buffer(), buffer_, 1, &region);
        d->device_table.vkEndCommandBuffer(cmd);
        const uint64_t wait = d->transferSignalled, signal = wait + 1;
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = wait ? 1 : 0;
        timeline.pWaitSemaphoreValues = &wait;
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &signal;
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.pNext = &timeline;
        submit.waitSemaphoreCount = wait ? 1 : 0;
        submit.pWaitSemaphores = &d->transferTimeline;
        submit.pWaitDstStageMask = &stage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &d->transferTimeline;
        if ((result = d->device_table.vkQueueSubmit(d->transferQueue, 1, &submit, VK_NULL_HANDLE)) != VK_SUCCESS) {
            d->device_table.vkFreeCommandBuffers(d->device, d->transferPool, 1, &cmd);
            return result;
        }
        d->transferSignalled = signal;
        commands.push_back({signal, cmd});
        if (!keepImports_ && hostImports_.count(host)) {
            auto found = hostImports_.find(host);
            retiredImports_.push_back({signal, std::move(found->second)});
            hostImports_.erase(found);
        }
    }
    *ticket = d->transferSignalled;
    return VK_SUCCESS;
}

size_t VulkanBuffer::residentBytes() const
{
    size_t total = 0;
    for (const auto& page : pages_) total += page.second.first;
    return total;
}

VkResult VulkanBuffer::importHostPointer(void* ptr, size_t count)
{
    // imports the aligned pages around [ptr, ptr + count); ptr is hostOffset_ bytes into them
    const uintptr_t align = owner_->host_pointer_alignment;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t first = start & ~(align - 1);
    const size_t size = ((start + count + align - 1) & ~(align - 1)) - first;
    if (size > owner_->host_import_max_size) return VK_ERROR_FEATURE_NOT_PRESENT;
    void* base = reinterpret_cast<void*>(first);
    hostOffset_ = start - first;
    size_ = size;

    VkMemoryHostPointerPropertiesEXT hostProps{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VkResult result = owner_->device_table.vkGetMemoryHostPointerPropertiesEXT(
        owner_->device, 
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, 
        base, 
        &hostProps
    );
    if (result != VK_SUCCESS) return result;

    VkExternalMemoryBufferCreateInfo externalInfo{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    externalInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.pNext = &externalInfo;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    result = owner_->device_table.vkCreateBuffer(owner_->device, &bufferInfo, nullptr, &buffer_);
    
    if (result != VK_SUCCESS) 
    {
        buffer_ = VK_NULL_HANDLE;
        return result;
    }

    VkMemoryRequirements requirements{};
    owner_->device_table.vkGetBufferMemoryRequirements(owner_->device, buffer_, &requirements);

    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(owner_->allocator, &props);
    uint32_t typeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        bool allowed = (requirements.memoryTypeBits & hostProps.memoryTypeBits & (1u << i)) != 0;
        if (allowed && (props->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { typeIndex = i; break; }
    }

    if (typeIndex == UINT32_MAX || requirements.size > size || size > props->memoryHeaps[props->memoryTypes[typeIndex].heapIndex].size) 
    {
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkImportMemoryHostPointerInfoEXT importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    importInfo.pHostPointer = base;

    VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocateInfo.pNext = &importInfo;
    allocateInfo.allocationSize = size;
    allocateInfo.memoryTypeIndex = typeIndex;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    result = owner_->device_table.vkAllocateMemory(owner_->device, &allocateInfo, nullptr, &memory);
    if (result != VK_SUCCESS) memory = VK_NULL_HANDLE;
    else result = owner_->device_table.vkBindBufferMemory(owner_->device, buffer_, memory, 0);
    
    if (result != VK_SUCCESS) 
    {
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        if (memory != VK_NULL_HANDLE) owner_->device_table.vkFreeMemory(owner_->device, memory, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return result;
    }

    allocInfo_.deviceMemory = memory;
    allocInfo_.size = size;
    imported_ = true;
    owner_->trackBuffer(this);
    return VK_SUCCESS;
}

void VulkanBuffer::release()
{
    if (buffer_ == VK_NULL_HANDLE) return;
    if (sparse_)
    {
        owner_->flush();
        waitUploads();
        hostImports_.clear();
        retiredImports_.clear();
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        for (VmaAllocation chunk : chunks_) vmaFreeMemory(owner_->allocator, chunk);
        chunks_.clear();
        free_.clear();
        pages_.clear();
        buffer_ = VK_NULL_HANDLE;
        return;
    }
    if (pool_)
    {
        owner_->flush();
        waitUploads();
        hostImports_.clear();
        retiredImports_.clear();
    }
    if (imported_) 
    {
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        owner_->device_table.vkFreeMemory(owner_->device, allocInfo_.deviceMemory, nullptr);
        buffer_ = VK_NULL_HANDLE;
        allocInfo_ = {};
        imported_ = false;
        return;
    }

    vmaDestroyBuffer(owner_->allocator, buffer_, allocation_);
    buffer_ = VK_NULL_HANDLE;
    allocation_ = VK_NULL_HANDLE;
    mappedData_ = nullptr;
}

VulkanBuffer::~VulkanBuffer()
{
    if (buffer_ == VK_NULL_HANDLE) return;
    if (!sparse_ && !pool_) owner_->untrackBuffer(this);
    release();
}

// imported host memory is host-coherent and has no VMA allocation
void VulkanBuffer::invalidate() { if (!imported()) vmaInvalidateAllocation(owner_->allocator, allocation_, 0, VK_WHOLE_SIZE); }
void VulkanBuffer::flush() { if (!imported()) vmaFlushAllocation(owner_->allocator, allocation_, 0, VK_WHOLE_SIZE); }
