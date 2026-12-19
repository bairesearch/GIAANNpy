"""GIAANNcmn_trainFusedSequence.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common train Fused Sequence

"""

from GIAANNcmn_globalDefs import *
import GIAANNcmn_segmentDistances as segmentDistances

if(optimiseTrainFusedSequenceUpdates):
	import os
	from torch.utils.cpp_extension import load
	import GIAANNcmn_trainColumnSteps
	if(trainRandomSegmentConnectionLearning):
		import GIAANNcmn_trainRandomSegmentConnections
	if(useGPUstockSparseTensorDriver):
		import GIAANNcmn_stockSparseTensorDriver as sparseDriver
	elif(useGPUCPUhybridCustomSparseTensorDriver):
		import GIAANNcmn_hybridGPUCPUcustomSparseTensorDriver as sparseDriver
	_extension = None


def prepare(sequence, concepts, starts, ends):
	result = None
	if(optimiseTrainFusedSequenceUpdates):
		if(not optimiseTrainSequenceBatch or not useSANI or not useSANIfeaturesAndColumns or not useSANIfeaturesAndColumnsInternal or multipleDendriticBranches or trainConnectionStrengthIncreaseColumnInternal or trainConnectionStrengthPOSdependence or trainConnectionStrengthLimitMax or trainConnectionStrengthLimitTanh or useTrainDuringInference or auxiliaryNeurons or SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens or SANIcolumnsLinkFirstSegmentToAllPriorTrainSeqTokens):
			raise RuntimeError(trainFusedInvalidInput)
		database = sequence.databaseNetworkObject
		features, subset = sequence.getObservedColumnFeatureIndices()
		if(subset.numel() != sequence.fs or not pt.equal(subset, pt.arange(sequence.fs))):
			raise RuntimeError(trainFusedInvalidInput)
		shape = [database.arrayNumberOfProperties, multipleDendriticBranchesNumber, arrayNumberOfSegments, database.c, database.f]
		steps = GIAANNcmn_trainColumnSteps.calculateColumnSteps(sequence, pt.device(trainSequenceBatchDeviceType)) if patchTrainColumnStepsRepeatedColumns else pt.arange(sequence.cs, dtype=pt.long)
		proximity = pt.ones(sequence.fs, dtype=arrayType)
		if(trainConnectionStrengthNormaliseWrtContextLength):
			proximity = trainConnectionStrengthProximityScale / pt.pow(pt.arange(sequence.fs, dtype=arrayType) + trainConnectionStrengthProximityDistanceOffset, trainConnectionStrengthProximityExponent)
		# Stock CUDA coalesces every raw packet. The hybrid driver uses a size threshold.
		# An ordered pair emits at most one column and one feature edge; each word
		# contributes at most one neuron update per segment. If both upper bounds
		# fit below dispatch size, use the ordinary batched trainer all the way.
		useDriverPackets = useGPUstockSparseTensorDriver or (useGPUCPUhybridCustomSparseTensorDriver and max(sequence.fs*(sequence.fs+1), sequence.fs*arrayNumberOfSegments) >= gpuCustomSparseTensorDriverMinEntries)
		# Request raw packets so repeated source/target pairs are sampled before coalescing.
		if(useDriverPackets or trainRandomSegmentConnectionLearning):
			preparePackets = getExtension().prepareDriverPackets
		else:
			preparePackets = getExtension().preparePackets
		result = preparePackets(optimiseTrainFusedSequenceUpdates, concepts, starts, ends, sequence.conceptIndicesInSequenceObservedTensor, features, steps, proximity, shape, arrayNumberOfSegmentsColumnType, arrayNumberOfFeatureSegmentsForNeuronActivation, arrayNumberOfSegmentsFeatureType, segmentDistances.columnsPerSegment, segmentDistances.featuresPerSegment, trainConnectionsAllowSelfTransitions, debugConnectNodesToNextNodesInSequenceOnly, debugConnectColumnsToNextColumnsInSequenceOnly, trainSequenceBatchZero, trainSequenceBatchOne, trainFusedSourceRank, trainFusedConnectionRank, trainFusedPropertyDimension, trainFusedBranchDimension, trainFusedSegmentDimension, trainFusedBucketDimension, trainFusedTargetConceptDimension, trainFusedTargetFeatureDimension, trainFusedInvalidInput)
		if(useDriverPackets or trainRandomSegmentConnectionLearning):
			neuronKeys, neurons, connectionKeys, connections = result
			if(trainRandomSegmentConnectionLearning):
				connections = GIAANNcmn_trainRandomSegmentConnections.sampleSparse(connections, trainFusedSegmentDimension)
			if(useDriverPackets):
				result = neuronKeys, sparseDriver.coalesceTensor(neurons), connectionKeys, sparseDriver.coalesceTensor(connections)
			else:
				result = neuronKeys, neurons.coalesce(), connectionKeys, connections.coalesce()
	return result


def getExtension():
	global _extension
	result = None
	if(optimiseTrainFusedSequenceUpdates):
		if(_extension is None):
			_extension = load(name=trainFusedExtensionName, sources=[os.path.join(os.path.dirname(__file__), trainFusedExtensionSource)], extra_cflags=trainSequenceBatchCompilerFlags, extra_ldflags=trainSequenceBatchLinkerFlags, with_cuda=False, verbose=False)
		result = _extension
	return result
