#include "PoTexture.h"
#include "PoVulkanDevice.h"
#include "PoTextureHandle.h"

#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <cmath>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>


namespace NPoTexturePrivate
{

    int get_index_of_texture(std::vector<std::filesystem::path> const &paths, std::filesystem::path const &path)
    {
        for (int index = 0; index < paths.size(); ++index)
        {
            if (paths[index] == path)
            {
                return index;
            }
        }
        return -1;
    }
}

VkSampler NPoTextureBehavior::create_texture_sampler(VkDevice device, VkPhysicalDevice physicalDevice)
{
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.anisotropyEnable = VK_TRUE;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);

    samplerInfo.maxAnisotropy = properties.limits.maxSamplerAnisotropy;

    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;

    samplerInfo.unnormalizedCoordinates = VK_FALSE;

    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    VkSampler sampler;
    if (vkCreateSampler(device, &samplerInfo, nullptr, &sampler) != VK_SUCCESS)
    {
        throw std::runtime_error("failed to create sampler!");
    }
    return sampler;
}


SPoTextureState NPoTextureBehavior::init(SPoTextureResources &outResources, SPoTextureSettings const &settings, 
    VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
    VkPhysicalDeviceMemoryProperties const &memoryProperties)
{
    SPoTextureState state;
    state.mDevice = device;

    stbi_uc *pPixels = stbi_load(settings.mPath.c_str(), &state.mWidth, &state.mHeight, &state.mChannels, STBI_rgb_alpha);
    state.mImageSize = state.mWidth * state.mHeight * 4;

    if (pPixels == nullptr)
    {
        throw std::runtime_error("failed to load texture image!");
    }

    switch (settings.mMipMapCreationType)
    {
    case EPoMipmapCreationType::None:
        state.mMipLevels = 1;
        break;
    case EPoMipmapCreationType::Max:
        state.mMipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(state.mWidth, state.mHeight)))) + 1;
        break;
    default:
        throw std::runtime_error("The requested mip map creation type is not implemented!");
        break;
    }
    VkBuffer stagingBuffer;
    VkDeviceMemory stagingBufferMemory;
    NPoVulkanDeviceBehavior::create_buffer(stagingBuffer, stagingBufferMemory,
        device, state.mImageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        memoryProperties);

    void *data;
    vkMapMemory(device, stagingBufferMemory, 0, state.mImageSize, 0, &data);
    memcpy(data, pPixels, static_cast<size_t>(state.mImageSize));
    vkUnmapMemory(device, stagingBufferMemory);

    stbi_image_free(pPixels);
    NPoVulkanDeviceBehavior::create_image(outResources.mImage, outResources.mImageMemory, device, state.mWidth, state.mHeight, state.mMipLevels, VK_SAMPLE_COUNT_1_BIT,
        settings.mImageFormat, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memoryProperties);
    NPoVulkanDeviceBehavior::transition_image_layout(device, commandPool, graphicsQueue, outResources.mImage, settings.mImageFormat, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, state.mMipLevels);

    NPoVulkanDeviceBehavior::copy_buffer_to_image(outResources.mImage, stagingBuffer, device, commandPool, graphicsQueue, static_cast<uint32_t>(state.mWidth), static_cast<uint32_t>(state.mHeight));

    NPoVulkanDeviceBehavior::generate_mipmaps(outResources.mImage, device, physicalDevice, commandPool, graphicsQueue,
        settings.mImageFormat, state.mWidth, state.mHeight, state.mMipLevels);

    vkDestroyBuffer(device, stagingBuffer, nullptr);
    vkFreeMemory(device, stagingBufferMemory, nullptr);

    outResources.mImageView = NPoVulkanDeviceBehavior::create_image_view(device, outResources.mImage, settings.mImageFormat, VK_IMAGE_ASPECT_COLOR_BIT, state.mMipLevels);
    outResources.mSampler = create_texture_sampler(device, physicalDevice);
    return state;
}

SPoTextureCollectionState NPoTextureBehavior::init_collection(SPoTextureCollectionResources &outResources, VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue, VkPhysicalDeviceMemoryProperties const &memoryProperties)
{
    SPoTextureCollectionState state;
    state.mCommandPool = commandPool;
    state.mDevice = device;
    state.mPhysicalDevice = physicalDevice;
    state.mGraphicsQueue = graphicsQueue;
    state.mMemoryProperties = memoryProperties;
    SPoTextureSettings textureSettings;
    NPoTextureBehavior::refresh_texture_asset(outResources, state, textureSettings.mPath.c_str());
    return state;
}

SPoTextureResources &NPoTextureBehavior::init_handle(SPoTextureHandle &outState, SPoTextureCollectionResources &inOutTextureCollectionResources, SPoTextureCollectionState &inOutTextureCollectionState, int const numFrames, char const *pTexture)
{
    using namespace NPoTexturePrivate;
    outState.mTexture = pTexture;

    // get the texture to see if it's available and fallback if needed
    int textureIndex = get_index_of_texture(inOutTextureCollectionState.mPaths, outState.mTexture);
    if (textureIndex < 0)
    {
        textureIndex = 0;
    }
    SPoTextureUpdateInfo &info = inOutTextureCollectionState.mUpdateInfo[textureIndex];
    bool const isTextureMissing = outState.mTexture != inOutTextureCollectionState.mPaths[textureIndex];
    if (isTextureMissing)
    {
        outState.mTexture = inOutTextureCollectionState.mPaths[textureIndex].string();
    }
    outState.mGeneration = info.mCurrentGeneration;
    int const internalIndex = outState.mGeneration % SPoTextureCollectionSettings::skMax;
    outState.mGenerationsInFlight.resize(numFrames, outState.mGeneration);
    outState.mTexturesInFlight.resize(numFrames, outState.mTexture);
    inOutTextureCollectionState.mTexturesStates[textureIndex][internalIndex].mReferences += numFrames;
    refresh_texture_asset(inOutTextureCollectionResources, inOutTextureCollectionState, outState.mTexture.c_str());
    return inOutTextureCollectionResources.mTexturesResources[textureIndex][internalIndex];
}
void NPoTextureBehavior::cleanup_handle(SPoTextureHandle &inOutState, SPoTextureCollectionResources &inOutTextureCollectionResources, SPoTextureCollectionState &inOutTextureCollectionState)
{
    using namespace NPoTexturePrivate;
    for (int frameIndex = 0; frameIndex < inOutState.mTexturesInFlight.size(); ++frameIndex)
    {
        int oldTextureIndex = get_index_of_texture(inOutTextureCollectionState.mPaths, inOutState.mTexturesInFlight[frameIndex]);
        if (oldTextureIndex < 0)
        {
            oldTextureIndex = 0;
        }
        // in case old one was actually forceably removed somehow check this condition first
        if (inOutState.mTexturesInFlight[frameIndex] == inOutTextureCollectionState.mPaths[oldTextureIndex])
        {
            int const oldGeneration = inOutState.mGenerationsInFlight[frameIndex];
            if (oldGeneration >= 0)
            {
                int const oldInternalIndex = oldGeneration % SPoTextureCollectionSettings::skMax;
                if (inOutTextureCollectionState.mTexturesStates[oldTextureIndex][oldInternalIndex].mGeneration == oldGeneration)
                {
                    inOutTextureCollectionState.mTexturesStates[oldTextureIndex][oldInternalIndex].mReferences--;
                }
            }
        }
    }
    // TODO : reconsider this, might make more sense to allow official texture resources to be at sync points (*currently not cleaning up)
    refresh_texture_asset(inOutTextureCollectionResources, inOutTextureCollectionState, inOutState.mTexture.c_str());

    inOutState = {};
}

bool NPoTextureBehavior::refresh_handle_frame(SPoTextureHandle &inOutState, SPoTextureResources **ppOutResources, SPoTextureCollectionResources &inOutTextureCollectionResources, SPoTextureCollectionState &inOutTextureCollectionState, int const frameIndex)
{
    using namespace NPoTexturePrivate;

    // get the texture to see if it's available and fallback if needed
    int textureIndex = get_index_of_texture(inOutTextureCollectionState.mPaths, inOutState.mTexture);
    if (textureIndex < 0)
    {
        textureIndex = 0;
    }
    SPoTextureUpdateInfo &info = inOutTextureCollectionState.mUpdateInfo[textureIndex];
    bool const isTextureMissing = inOutState.mTexture != inOutTextureCollectionState.mPaths[textureIndex];
    if (isTextureMissing)
    {
        inOutState.mTexture = inOutTextureCollectionState.mPaths[textureIndex].string();
    }
    inOutState.mGeneration = info.mCurrentGeneration;
    
    // see if this frame in flight needs to be updated to match
    bool const selectionChanged = (inOutState.mTexture != inOutState.mTexturesInFlight[frameIndex]);
    bool const versionChanged = !selectionChanged && inOutState.mGenerationsInFlight[frameIndex] != inOutState.mGeneration;
    
    int const internalIndex = inOutState.mGeneration % SPoTextureCollectionSettings::skMax;

    if (versionChanged)
    {
        int oldGeneration = inOutState.mGenerationsInFlight[frameIndex];
        if (oldGeneration >= 0)
        {
            int const oldInternalIndex = oldGeneration % SPoTextureCollectionSettings::skMax;
            if (inOutTextureCollectionState.mTexturesStates[textureIndex][oldInternalIndex].mGeneration == oldGeneration)
            {
                inOutTextureCollectionState.mTexturesStates[textureIndex][oldInternalIndex].mReferences--;
            }
        }
        inOutState.mGenerationsInFlight[frameIndex] = inOutState.mGeneration;
        inOutTextureCollectionState.mTexturesStates[textureIndex][internalIndex].mReferences++;
    }
    else if (selectionChanged)
    {
        int oldTextureIndex = get_index_of_texture(inOutTextureCollectionState.mPaths, inOutState.mTexturesInFlight[frameIndex]);
        if (oldTextureIndex < 0)
        {
            oldTextureIndex = 0;
        }
        // in case old one was actually forceably removed somehow check this condition first
        if (inOutState.mTexturesInFlight[frameIndex] == inOutTextureCollectionState.mPaths[oldTextureIndex])
        {
            int const oldGeneration = inOutState.mGenerationsInFlight[frameIndex];
            if (oldGeneration >= 0)
            {
                int const oldInternalIndex = oldGeneration % SPoTextureCollectionSettings::skMax;
                if (inOutTextureCollectionState.mTexturesStates[oldTextureIndex][oldInternalIndex].mGeneration == oldGeneration)
                {
                    inOutTextureCollectionState.mTexturesStates[oldTextureIndex][oldInternalIndex].mReferences--;
                }
            }
        }
        inOutState.mGenerationsInFlight[frameIndex] = inOutState.mGeneration;
        inOutState.mTexturesInFlight[frameIndex] = inOutState.mTexture;
        inOutTextureCollectionState.mTexturesStates[textureIndex][internalIndex].mReferences++;
    }
    bool const isAnyChanged = versionChanged || selectionChanged;

    if (isAnyChanged)
    {
        refresh_texture_asset(inOutTextureCollectionResources, inOutTextureCollectionState, inOutState.mTexture.c_str());
    }
    if (ppOutResources)
    {
        *ppOutResources = &inOutTextureCollectionResources.mTexturesResources[textureIndex][internalIndex];
    }
    return isAnyChanged;
}

void NPoTextureBehavior::cleanup_collection(SPoTextureCollectionResources &inOutResources, SPoTextureCollectionState &inOutState)
{
    for (int i = 0; i < inOutResources.mTexturesResources.size(); ++i)
    {
        int const num = inOutState.mUpdateInfo[i].mCurrentGeneration >= SPoTextureCollectionSettings::skMax ?
            SPoTextureCollectionSettings::skMax : (inOutState.mUpdateInfo[i].mCurrentGeneration + 1);
        for (int j = 0; j < num; ++j)
        {
            cleanup(inOutResources.mTexturesResources[i][j], inOutState.mTexturesStates[i][j], {});
        }
    }
    inOutResources = {};
    inOutState = {};
}

SPoTextureResources &NPoTextureBehavior::get_texture_asset(SPoTextureState **ppOutTextureState, SPoTextureCollectionResources &textureCollectionResources, SPoTextureCollectionState &textureCollectionState, char const *texturePath)
{
    using namespace NPoTexturePrivate;
    if (textureCollectionState.mUpdateInfo.size() == 0)
    {
        throw std::runtime_error("Missing default texture!");
    }
    int textureIndex = get_index_of_texture(textureCollectionState.mPaths, texturePath);
    if (textureIndex < 0)
    {
        textureIndex = 0;
    }

    int const internalIndex = textureCollectionState.mUpdateInfo[textureIndex].mCurrentGeneration % SPoTextureCollectionSettings::skMax;
    if (ppOutTextureState != nullptr)
    {
        *ppOutTextureState = textureCollectionState.mTexturesStates[textureIndex].data() + internalIndex;
    }
    return textureCollectionResources.mTexturesResources[textureIndex][internalIndex];
}

bool NPoTextureBehavior::refresh_texture_asset(SPoTextureCollectionResources &inOutResources, SPoTextureCollectionState &inOutState, char const *texturePath)
{
    using namespace NPoTexturePrivate;

    std::filesystem::path textureFilePath = texturePath;
    int textureIndex = get_index_of_texture(inOutState.mPaths, textureFilePath);
    bool const isExisting = textureIndex >= 0;
    std::error_code code;
    if (!std::filesystem::exists(textureFilePath, code) || code.value() != 0)
    {
        return false;
    }

    std::filesystem::file_time_type latestWriteTime = std::filesystem::last_write_time(textureFilePath, code);
    if ((isExisting && inOutState.mUpdateInfo[textureIndex].mTime == latestWriteTime) || code.value() != 0)
    {
        return false;
    }
    if (isExisting)
    {
        // do any prep for reloading the texture
    }
    SPoTextureSettings settings;
    settings.mPath = texturePath;
    SPoTextureResources resources;
    SPoTextureState state = 
        init(resources, settings, inOutState.mDevice, inOutState.mPhysicalDevice, inOutState.mCommandPool, inOutState.mGraphicsQueue, inOutState.mMemoryProperties);
    if (!isExisting)
    {
        inOutResources.mTexturesResources.emplace_back();
        inOutState.mTexturesStates.emplace_back();
        inOutState.mPaths.push_back(textureFilePath);
        inOutState.mUpdateInfo.push_back({ .mTime = latestWriteTime, .mCurrentGeneration = 0 });
        textureIndex = static_cast<int>(inOutResources.mTexturesResources.size() - 1);
    }
    else
    {
        inOutState.mUpdateInfo[textureIndex].mTime = latestWriteTime;
        inOutState.mUpdateInfo[textureIndex].mCurrentGeneration++;
    }
    int const generationIndex = inOutState.mUpdateInfo[textureIndex].mCurrentGeneration % SPoTextureCollectionSettings::skMax;
    SPoTextureResources &textureResourcesEntry = inOutResources.mTexturesResources[textureIndex][generationIndex];
    SPoTextureState &stateEntry = inOutState.mTexturesStates[textureIndex][generationIndex];
    state.mGeneration = inOutState.mUpdateInfo[textureIndex].mCurrentGeneration;
    if (inOutState.mUpdateInfo[textureIndex].mCurrentGeneration >= SPoTextureCollectionSettings::skMax)
    {
        cleanup(textureResourcesEntry, stateEntry, settings);
    }
    textureResourcesEntry = std::move(resources);
    stateEntry = state;
    return true;
}

void NPoTextureBehavior::cleanup(SPoTextureResources &inOutResources, SPoTextureState &inOutState, SPoTextureSettings const &settings)
{
    vkDestroySampler(inOutState.mDevice, inOutResources.mSampler, nullptr);
    vkDestroyImageView(inOutState.mDevice, inOutResources.mImageView, nullptr);
    vkDestroyImage(inOutState.mDevice, inOutResources.mImage, nullptr);
    vkFreeMemory(inOutState.mDevice, inOutResources.mImageMemory, nullptr);
    inOutResources = {};
    inOutState = {};
}
