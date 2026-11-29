#pragma once

#include "PoGlfw.h"

#include "PoGlm.h"

#include <array>
#include <string>
#include <filesystem>


// TODO : Will want to be able to dynamically build the vertex information
// Should be able to query the shader for all types and sizes required
// Then should be able to map these to VkVertexInputAttributeDescriptions
// When loading the model info in, will need to be able to detect when there is 
// missing data and fill in with defaults.

struct Vertex
{
	glm::vec3 pos;
	glm::vec3 color;
	glm::vec2 texCoord;

	bool operator==(const Vertex &other) const
	{
		return pos == other.pos && color == other.color && texCoord == other.texCoord;
	}

	static VkVertexInputBindingDescription getBindingDescription()
	{
		VkVertexInputBindingDescription bindingDescription{};
		bindingDescription.binding = 0;
		bindingDescription.stride = sizeof(Vertex);
		bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		return bindingDescription;
	}

	static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions()
	{
		std::array<VkVertexInputAttributeDescription, 3> attributeDescriptions{};
		attributeDescriptions[0].binding = 0;
		attributeDescriptions[0].location = 0;
		attributeDescriptions[0].format = VK_FORMAT_R32G32B32_SFLOAT;
		attributeDescriptions[0].binding = offsetof(Vertex, pos);

		attributeDescriptions[1].binding = 0;
		attributeDescriptions[1].location = 1;
		attributeDescriptions[1].format = VK_FORMAT_R32G32B32_SFLOAT;
		attributeDescriptions[1].offset = offsetof(Vertex, color);

		attributeDescriptions[2].binding = 0;
		attributeDescriptions[2].location = 2;
		attributeDescriptions[2].format = VK_FORMAT_R32G32_SFLOAT;
		attributeDescriptions[2].offset = offsetof(Vertex, texCoord);

		return attributeDescriptions;
	}
};



namespace std
{
	template<> struct hash<Vertex>
	{
		size_t operator()(Vertex const &vertex) const
		{
			return ((hash<glm::vec3>()(vertex.pos) ^ (hash<glm::vec3>()(vertex.color) << 1)) >> 1) ^ (hash<glm::vec2>()(vertex.texCoord) << 1);
		}
	};
}

struct SPoMeshSettings
{
	std::string mDefaultPath = "models/viking_room.obj";


};

struct SPoMeshState
{
	VkDevice mDevice = VK_NULL_HANDLE;
};

struct SPoMeshResources
{
	std::vector<Vertex> mVertices;
	std::vector<uint32_t> mIndices;
	VkBuffer mVertexBuffer = VK_NULL_HANDLE;
	VkDeviceMemory mVertexBufferMemory = VK_NULL_HANDLE;
	VkBuffer mIndexBuffer = VK_NULL_HANDLE;
	VkDeviceMemory mIndexBufferMemory = VK_NULL_HANDLE;
};

struct SPoMeshUpdateInfo
{
	std::filesystem::file_time_type mTime = {};
	int mCurrentGeneration = -1;
};


struct SPoMeshCollectionSettings
{
	static int const skMax = 3;
	SPoMeshSettings mMesh;
};

struct SPoMeshCollectionState
{
	std::vector<std::filesystem::path> mPaths = {};
	std::vector<SPoMeshUpdateInfo> mUpdateInfo = {};
	VkDevice mDevice = VK_NULL_HANDLE;
	VkPhysicalDevice mPhysicalDevice = VK_NULL_HANDLE;
	VkCommandPool mCommandPool = VK_NULL_HANDLE;
	VkQueue mGraphicsQueue = VK_NULL_HANDLE;
	VkPhysicalDeviceMemoryProperties mMemoryProperties = {};
	std::vector<std::array<SPoMeshState, SPoMeshCollectionSettings::skMax>> mMeshesStates = {};
};

struct SPoMeshCollectionResources
{
	std::vector<std::array<SPoMeshResources, SPoMeshCollectionSettings::skMax>> mMeshesResources = {};
};

namespace NPoMeshBehavior
{
	SPoMeshState init(SPoMeshResources &outResources, SPoMeshSettings const settings,
		VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
		VkPhysicalDeviceMemoryProperties const &memoryProperties);

	SPoMeshCollectionState init_collection(SPoMeshCollectionResources &outResources, VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
		VkPhysicalDeviceMemoryProperties const &memoryProperties);

	void cleanup_collection(SPoMeshCollectionResources &inOutResources, SPoMeshCollectionState &inOutState);

	SPoMeshResources *get_mesh_asset(SPoMeshState **pOutMeshState, SPoMeshCollectionResources &meshCollectionResources, SPoMeshCollectionState &meshCollectionState, char const *meshPath);
	bool refresh_mesh_asset(SPoMeshCollectionResources &inOutResources, SPoMeshCollectionState &inOutState, char const *meshPath);

	void cleanup(SPoMeshResources &inOutResources, SPoMeshState &inOutState, SPoMeshSettings const &settings);
}