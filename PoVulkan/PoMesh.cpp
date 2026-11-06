#include "PoMesh.h"
#include "PoVulkanDevice.h"


#include <vector>

#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>

// TODO : I am thinking I might want to rename these as PoVulkanMeshses since they are very specific to vulkan implementation

namespace std
{
	template<> struct hash<Vertex>;
}

namespace NPoMeshPrivate
{

	void load_model(std::vector<Vertex> &outVertices, std::vector<uint32_t> &outIndices, SPoMeshSettings const &settings)
	{
		tinyobj::attrib_t attrib;
		std::vector<tinyobj::shape_t> shapes;
		std::vector<tinyobj::material_t> materials;
		std::string err;
		std::string warning;

		if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &err, &warning, settings.mDefaultPath.c_str()))
		{
			throw std::runtime_error(err);
		}
		std::unordered_map<Vertex, uint32_t> uniqueVertices{};


		for (const auto &shape : shapes)
		{
			for (const auto &index : shape.mesh.indices)
			{
				Vertex vertex{};

				vertex.pos = {
					attrib.vertices[3 * index.vertex_index + 0],
					attrib.vertices[3 * index.vertex_index + 1],
					attrib.vertices[3 * index.vertex_index + 2]
				};
				if (index.texcoord_index >= 0)
				{
					vertex.texCoord = {
						attrib.texcoords[2 * index.texcoord_index + 0],
						1.0 - attrib.texcoords[2 * index.texcoord_index + 1]
					};
				}
				else
				{
					vertex.texCoord = {0.0, 0.0};
				}
				vertex.color = { 1.0f, 1.0f, 1.0f };

				if (uniqueVertices.count(vertex) == 0)
				{
					uniqueVertices[vertex] = static_cast<uint32_t>(outVertices.size());
					outVertices.push_back(vertex);
				}
				outIndices.push_back(uniqueVertices[vertex]);
			}
		}
	}
	int get_index_of_mesh(std::vector<std::filesystem::path> const &paths, std::filesystem::path const &path)
	{
		for (int meshIndex = 0; meshIndex < paths.size(); ++meshIndex)
		{
			if (paths[meshIndex] == path)
			{
				return meshIndex;
			}
		}
		return -1;
	}
}

SPoMeshState NPoMeshBehavior::init(SPoMeshResources &outResources, SPoMeshSettings const settings,
	VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
	VkPhysicalDeviceMemoryProperties const &memoryProperties)
{
    SPoMeshState state = {};
	state.mDevice = device;
	NPoMeshPrivate::load_model(outResources.mVertices, outResources.mIndices, settings);

	VkDeviceSize vertexBufferSize = sizeof(outResources.mVertices[0]) * outResources.mVertices.size();

	VkBuffer stagingBuffer;
	VkDeviceMemory stagingBufferMemory;
	NPoVulkanDeviceBehavior::create_buffer(stagingBuffer, stagingBufferMemory,
		device, vertexBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		memoryProperties);

	void *data;
	vkMapMemory(device, stagingBufferMemory, 0, vertexBufferSize, 0, &data);
	memcpy(data, outResources.mVertices.data(), (size_t)vertexBufferSize);
	vkUnmapMemory(device, stagingBufferMemory);

	NPoVulkanDeviceBehavior::create_buffer(outResources.mVertexBuffer, outResources.mVertexBufferMemory,
		device, vertexBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memoryProperties);

	NPoVulkanDeviceBehavior::copy_buffer(outResources.mVertexBuffer, stagingBuffer, device, commandPool, graphicsQueue, vertexBufferSize);

	vkDestroyBuffer(device, stagingBuffer, nullptr);
	vkFreeMemory(device, stagingBufferMemory, nullptr);

	VkDeviceSize indexBufferSize = sizeof(outResources.mIndices[0]) * outResources.mIndices.size();

	NPoVulkanDeviceBehavior::create_buffer(stagingBuffer, stagingBufferMemory,
		device, indexBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		memoryProperties);

	vkMapMemory(device, stagingBufferMemory, 0, indexBufferSize, 0, &data);
	memcpy(data, outResources.mIndices.data(), (size_t)indexBufferSize);
	vkUnmapMemory(device, stagingBufferMemory);

	NPoVulkanDeviceBehavior::create_buffer(outResources.mIndexBuffer, outResources.mIndexBufferMemory,
		device, indexBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memoryProperties);

	NPoVulkanDeviceBehavior::copy_buffer(outResources.mIndexBuffer, stagingBuffer, device, commandPool, graphicsQueue, indexBufferSize);
	
	vkDestroyBuffer(device, stagingBuffer, nullptr);
	vkFreeMemory(device, stagingBufferMemory, nullptr);
    return state;
}

SPoMeshCollectionState NPoMeshBehavior::init_collection(SPoMeshCollectionResources &outResources, VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
	VkPhysicalDeviceMemoryProperties const &memoryProperties)
{
	SPoMeshCollectionState state;
	state.mCommandPool = commandPool;
	state.mDevice = device;
	state.mPhysicalDevice = physicalDevice;
	state.mGraphicsQueue = graphicsQueue;
	state.mMemoryProperties = memoryProperties;
	return state;
}

void NPoMeshBehavior::cleanup_collection(SPoMeshCollectionResources &inOutResources, SPoMeshCollectionState &inOutState)
{
	for (int i = 0; i < inOutResources.mMeshesResources.size(); ++i)
	{
		int const num = inOutState.mUpdateInfo[i].mCurrentGeneration >= SPoMeshCollectionSettings::skMax ? SPoMeshCollectionSettings::skMax : (inOutState.mUpdateInfo[i].mCurrentGeneration + 1);
		for (int j = 0; j < num; ++j)
		{
			cleanup(inOutResources.mMeshesResources[i][j], inOutState.mMeshesStates[i][j], {});
		}
	}
	inOutResources = {};
	inOutState = {};
}
SPoMeshResources *NPoMeshBehavior::get_mesh_asset(SPoMeshState **ppOutMeshState, SPoMeshCollectionResources &meshCollectionResources, SPoMeshCollectionState &meshCollectionState, char const *meshPath)
{
	using namespace NPoMeshPrivate;
	int meshIndex = get_index_of_mesh(meshCollectionState.mPaths, meshPath);
	if (meshIndex < 0)
	{
		if (ppOutMeshState != nullptr)
		{
			*ppOutMeshState = nullptr;
		}
		return nullptr;
	}
	int const internalIndex = meshCollectionState.mUpdateInfo[meshIndex].mCurrentGeneration % SPoMeshCollectionSettings::skMax;
	if (ppOutMeshState != nullptr)
	{
		*ppOutMeshState = meshCollectionState.mMeshesStates[meshIndex].data() + internalIndex;
	}
	return meshCollectionResources.mMeshesResources[meshIndex].data() + internalIndex;



}
bool NPoMeshBehavior::refresh_mesh_asset(SPoMeshCollectionResources &inOutResources, SPoMeshCollectionState &inOutState, char const *meshPath)
{
	using namespace NPoMeshPrivate;
	std::filesystem::path meshFilePath = meshPath;
	int meshIndex = get_index_of_mesh(inOutState.mPaths, meshPath);
	bool const isExistingMesh = meshIndex >= 0;
	std::error_code code;
	if (!std::filesystem::exists(meshFilePath, code) || code.value() != 0)
	{
		return false;
	}
	std::filesystem::file_time_type latestWriteTime = std::filesystem::last_write_time(meshFilePath, code);
	if ((isExistingMesh && inOutState.mUpdateInfo[meshIndex].mTime == latestWriteTime) || code.value() != 0)
	{
		return false; // no refresh necessary
	}
	if (isExistingMesh)
	{
		// do any prep for reloading a mesh
	}
	SPoMeshSettings settings;
	settings.mDefaultPath = meshPath;
	SPoMeshResources resources;
	SPoMeshState state =
		init(resources, settings, inOutState.mDevice, inOutState.mPhysicalDevice, inOutState.mCommandPool, inOutState.mGraphicsQueue, inOutState.mMemoryProperties);
	
	
	if (!isExistingMesh)
	{
		inOutResources.mMeshesResources.emplace_back();
		inOutState.mMeshesStates.emplace_back();
		inOutState.mPaths.push_back(meshFilePath);
		inOutState.mUpdateInfo.push_back({ .mTime = latestWriteTime, .mCurrentGeneration = 0 });
		meshIndex = static_cast<int>(inOutResources.mMeshesResources.size() - 1);
	}
	else
	{
		inOutState.mUpdateInfo[meshIndex].mTime = latestWriteTime;
		inOutState.mUpdateInfo[meshIndex].mCurrentGeneration++;
	}
	int const generationIndex = inOutState.mUpdateInfo[meshIndex].mCurrentGeneration % SPoMeshCollectionSettings::skMax;
	SPoMeshResources &meshResourcesEntry = inOutResources.mMeshesResources[meshIndex][generationIndex];
	SPoMeshState &stateEntry = inOutState.mMeshesStates[meshIndex][generationIndex];
	if (inOutState.mUpdateInfo[meshIndex].mCurrentGeneration >= SPoMeshCollectionSettings::skMax)
	{
		cleanup(meshResourcesEntry, stateEntry, settings);
	}
	meshResourcesEntry = std::move(resources);
	stateEntry = state;
	


	return true;
}

void NPoMeshBehavior::cleanup(SPoMeshResources &inOutResources, SPoMeshState &inOutState, SPoMeshSettings const &settings)
{
	vkDestroyBuffer(inOutState.mDevice, inOutResources.mVertexBuffer, nullptr);
	vkFreeMemory(inOutState.mDevice, inOutResources.mVertexBufferMemory, nullptr);

	vkDestroyBuffer(inOutState.mDevice, inOutResources.mIndexBuffer, nullptr);
	vkFreeMemory(inOutState.mDevice, inOutResources.mIndexBufferMemory, nullptr);

    inOutResources = {};
    inOutState = {};
}