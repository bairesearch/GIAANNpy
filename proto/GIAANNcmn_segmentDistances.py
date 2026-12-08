"""GIAANNcmn_segmentDistances.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
Map sequence distances to SANI segments in training and inference.

"""

from GIAANNcmn_globalDefs import *

# Spatial and unsegmented layouts do not configure temporal grouping.
columnsPerSegment = 1
featuresPerSegment = 1
if(useSANI and useModalityNLP):
	columnsPerSegment = arrayNumberOfColumnsPerColumnTypeSegment
	featuresPerSegment = arrayNumberOfFeaturesPerFeatureTypeSegment
	if(type(columnsPerSegment) is not int or columnsPerSegment <= 0 or type(featuresPerSegment) is not int or featuresPerSegment <= 0):
		raise ValueError(f"{arrayNumberOfColumnsPerColumnTypeSegment=}, {arrayNumberOfFeaturesPerFeatureTypeSegment=}")

if(useSANI and useSANIcolumns):
	adjacentColumnSegment = arrayIndexSegmentAdjacentColumn if columnsPerSegment == 1 else arrayIndexSegmentLastColumn


def columnLikelihoodSegment(distance):
	if(inferenceColumnLikelihood and columnsPerSegment > 1):
		result = arrayIndexSegmentLastColumn - columnDistance(distance, useSANIfeaturesAndColumnsInternal) + int(not useSANIfeaturesAndColumnsInternal)
	else:
		result = arrayIndexSegmentLastColumn - distance
	return result


def columnDistance(distance, includeInternal):
	"""Return a zero-based group for internal columns or a one-based group for external columns."""
	result = distance
	if(columnsPerSegment > 1):
		if(includeInternal):
			result = distance // columnsPerSegment
		else:
			result = (distance - 1) // columnsPerSegment + 1
	return result


def featureDistance(distance):
	"""Return the one-based feature group. In LIF the nearest group targets the soma."""
	# A self-transition shares the nearest feature connection.
	result = distance.clamp(min=1) if pt.is_tensor(distance) else max(distance, 1)
	if(featuresPerSegment > 1):
		result = (result - 1) // featuresPerSegment + 1
	return result


def activeFeatureSegments(wordPosition):
	if(featuresPerSegment > 1):
		wordPosition = wordPosition // featuresPerSegment
	return wordPosition + 1
