#pragma once

#include <algorithm>
#include <cstdint>

namespace segmentDistances
{
	inline int64_t columnDistance(int64_t distance, int64_t width, bool includeInternal)
	{
		int64_t result = distance;
		if(width > 1 && distance > 0)
		{
			result = includeInternal ? distance / width : (distance - 1) / width + 1;
		}
		return result;
	}

	inline int64_t featureDistance(int64_t wordDistance, int64_t width)
	{
		int64_t result = std::max<int64_t>(1, wordDistance);
		if(width > 1)
		{
			result = (result - 1) / width + 1;
		}
		return result;
	}
}
