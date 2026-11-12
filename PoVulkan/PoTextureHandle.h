#pragma once
#include <string>
#include <vector>

struct SPoTextureHandle
{
	std::string mTexture;
	int mGeneration = -1;
	std::vector<std::string> mTexturesInFlight;
	std::vector<int> mGenerationsInFlight;
};