#include "PoFrameContext.h"
#include "PoVulkanDevice.h"

SPoFrameContextState NPoFrameContext::init(SPoFrameContextResources &outResources, SPoFrameContextSettings const &settings,
    VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties)
{
    SPoFrameContextState state = SPoFrameContextState();
    state.mDevice = device;
    // TODO : FIGURE OUT SIZE
    VkDeviceSize bufferSize = settings.mInitialSize;

    NPoVulkanDeviceBehavior::create_buffer(outResources.mUniformBuffer, outResources.mUniformBufferMemory,
        device, bufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        memoryProperties);
    return state;
}
/*
* Every frame context 
* - input a draw command
*   - mesh id, shader id, shadercursor
* 
*/

void NPoFrameContext::write_descriptor(SPoFrameContextCollectionResources &inOutResources, SPoFrameContextCollectionState &inOutState, VkDescriptorSet const descriptorSet, void *pMemory, uint32_t const size, int const frameIndex)
{
    
}

void NPoFrameContext::cleanup(SPoFrameContextResources &inOutResources, SPoFrameContextState &inOutState, SPoFrameContextState const &settings)
{
    if (inOutResources.mUniformBufferMemory != VK_NULL_HANDLE)
    {
        vkUnmapMemory(inOutState.mDevice, inOutResources.mUniformBufferMemory);
        vkFreeMemory(inOutState.mDevice, inOutResources.mUniformBufferMemory, nullptr);
    }
    vkDestroyBuffer(inOutState.mDevice, inOutResources.mUniformBuffer, nullptr);

    inOutResources = {};
    inOutState = {};
}
