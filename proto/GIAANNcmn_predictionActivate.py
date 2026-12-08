"""GIAANNcmn_predictionActivate.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common Prediction Activate

"""

import torch as pt

from GIAANNcmn_globalDefs import *
import GIAANNcmn_segmentDistances as segmentDistances
if(useGPUcustomSparseTensorDriver):
	import GIAANNcmn_gpuCustomSparseTensorDriver as sparseDriver
elif(useGPUCPUhybridCustomSparseTensorDriver):
	import GIAANNcmn_hybridGPUCPUcustomSparseTensorDriver as sparseDriver
if(trainDendriticBranchesPredictionErrorCorrection):
	import GIAANNcmn_dendriticPredictionErrorCorrection
if(inferenceContextLikelihood):
	import GIAANNcmn_predictionContextLikelihood
import GIAANNcmn_sparseTensors
import GIAANNcmn_inferenceDuringTrain


def decrementActivationDense(featureNeuronsActivation, activationDecrement):
	if(inferenceLeakyIntegrateAndFire):
		raise RuntimeError("decrementActivationDense error: legacy activation decrement is unavailable with inferenceLeakyIntegrateAndFire")
	else:
		if(inferenceDecrementActivationsNonlinear):
			featureNeuronsActivation = featureNeuronsActivation * (1-activationDecrement)
		else:
			featureNeuronsActivation = featureNeuronsActivation - activationDecrementPerPredictedSequence
	return featureNeuronsActivation

def decrementActivation(featureNeuronsActivation, activationDecrement):
	if(inferenceLeakyIntegrateAndFire):
		raise RuntimeError("decrementActivation error: legacy activation decrement is unavailable with inferenceLeakyIntegrateAndFire")
	else:
		if(inferenceDecrementActivationsNonlinear):
			featureNeuronsActivation = featureNeuronsActivation * (1-activationDecrement)
		else:
			featureNeuronsActivation = GIAANNcmn_sparseTensors.subtractValueFromSparseTensorValues(featureNeuronsActivation, activationDecrementPerPredictedSequence)
	return featureNeuronsActivation

def calculateLeakyIntegrateAndFireBranchColumnFeatureKeys(branchIndices, columnIndices, featureIndices, maxConcepts, maxFeatures):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		if(branchIndices is None or columnIndices is None or featureIndices is None):
			raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: index tensors must not be None")
		if(branchIndices.dim() != 1 or columnIndices.dim() != 1 or featureIndices.dim() != 1 or branchIndices.shape != columnIndices.shape or branchIndices.shape != featureIndices.shape):
			raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: index tensors must be one-dimensional with identical shapes")
		if(branchIndices.dtype != pt.long or columnIndices.dtype != pt.long or featureIndices.dtype != pt.long):
			raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: index tensors must use torch.long")
		if(branchIndices.device != columnIndices.device or branchIndices.device != featureIndices.device):
			raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: index tensors must use the same device")
		if(not isinstance(maxConcepts, int) or isinstance(maxConcepts, bool) or maxConcepts <= arrayIndexSegmentFirst or not isinstance(maxFeatures, int) or isinstance(maxFeatures, bool) or maxFeatures <= arrayIndexSegmentFirst):
			raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: tensor dimensions must be positive integers")
		if(branchIndices.numel() > arrayIndexSegmentFirst):
			if(bool(pt.any(branchIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(branchIndices >= multipleDendriticBranchesNumber).item())):
				raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: branch index out of range")
			if(bool(pt.any(columnIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(columnIndices >= maxConcepts).item())):
				raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: concept index out of range")
			if(bool(pt.any(featureIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(featureIndices >= maxFeatures).item())):
				raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: feature index out of range")
		if(multipleDendriticBranchesNumber*maxConcepts*maxFeatures > pt.iinfo(pt.long).max):
			raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: encoded key range exceeds torch.long")
		result = (branchIndices*maxConcepts+columnIndices)*maxFeatures+featureIndices
	else:
		raise RuntimeError("calculateLeakyIntegrateAndFireBranchColumnFeatureKeys error: requires inferenceLeakyIntegrateAndFire")
	return result

def propagateLeakyIntegrateAndFireActivationsEnforceLastSegment(globalFeatureNeuronsActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		if(globalFeatureNeuronsActivation is None or not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("propagateLeakyIntegrateAndFireActivationsEnforceLastSegment error: globalFeatureNeuronsActivation must be sparse")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		activationIndices = activationSparse.indices()
		activationValues = activationSparse.values()
		maxConcepts = activationSparse.shape[inferenceLeakyIntegrateAndFireConceptDimension]
		maxFeatures = activationSparse.shape[inferenceLeakyIntegrateAndFireFeatureDimension]
		if(inferenceLeakyIntegrateAndFireHasFeatureDendrites):
			lastSegmentMask = (activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentLast) & (activationValues > 0)
			somaActivationFromLastSegmentKeys = calculateLeakyIntegrateAndFireBranchColumnFeatureKeys(activationIndices[inferenceLeakyIntegrateAndFireBranchDimension, lastSegmentMask].long(), activationIndices[inferenceLeakyIntegrateAndFireConceptDimension, lastSegmentMask].long(), activationIndices[inferenceLeakyIntegrateAndFireFeatureDimension, lastSegmentMask].long(), int(maxConcepts), int(maxFeatures))
		else:
			somaActivationFromLastSegmentKeys = pt.empty((arrayIndexSegmentFirst,), dtype=pt.long, device=activationSparse.device)
			if(useSANIcolumns and inferenceReviewPatch4ColumnTerminalEligibility):
				lastSegmentMask = (activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentLastColumn) & (activationValues > arrayIndexSegmentFirst)
				somaActivationFromLastSegmentKeys = calculateLeakyIntegrateAndFireBranchColumnFeatureKeys(activationIndices[inferenceLeakyIntegrateAndFireBranchDimension, lastSegmentMask].long(), activationIndices[inferenceLeakyIntegrateAndFireConceptDimension, lastSegmentMask].long(), activationIndices[inferenceLeakyIntegrateAndFireFeatureDimension, lastSegmentMask].long(), int(maxConcepts), int(maxFeatures))
		if(somaActivationFromLastSegmentKeys.numel() > 0):
			somaActivationFromLastSegmentKeys = pt.unique(somaActivationFromLastSegmentKeys, sorted=True)
		globalFeatureNeuronsActivationResult = propagateLeakyIntegrateAndFireActivations(globalFeatureNeuronsActivation)
		result = globalFeatureNeuronsActivationResult, somaActivationFromLastSegmentKeys
	else:
		raise RuntimeError("propagateLeakyIntegrateAndFireActivationsEnforceLastSegment error: requires inferenceLeakyIntegrateAndFire enforceLastSegmentMustBeActive")
	return result

def propagateLeakyIntegrateAndFireActivations(globalFeatureNeuronsActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		if(globalFeatureNeuronsActivation is None):
			raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: globalFeatureNeuronsActivation is None")
		if(not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: globalFeatureNeuronsActivation must be sparse")
		if(globalFeatureNeuronsActivation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: activation tensor shape is invalid")
		if(arrayIndexSegmentSoma != arrayNumberOfSegments-1):
			raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: soma must be the final segment")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		activationIndices = activationSparse.indices()
		activationValues = activationSparse.values()
		if(activationValues.numel() > 0):
			if(not bool(pt.all(pt.isfinite(activationValues)).item())):
				raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: activation values must be finite")
			if(bool(pt.any(activationValues < 0).item())):
				raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: activation values must be non-negative")
			segmentIndices = activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension]
			branchIndices = activationIndices[inferenceLeakyIntegrateAndFireBranchDimension]
			if(bool(pt.any(segmentIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(segmentIndices > arrayIndexSegmentSoma).item())):
				raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: segment index out of range")
			if(bool(pt.any(branchIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(branchIndices >= multipleDendriticBranchesNumber).item())):
				raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: branch index out of range")
		if(optimiseInferenceSparsePropagation):
			result = propagateOrderedLeakyIntegrateAndFireActivations(activationSparse)
		else:
			dendriticMask = activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] < arrayIndexSegmentSoma
			somaMask = activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentSoma
			stationaryColumnIndices = pt.empty((activationIndices.shape[0], arrayIndexSegmentFirst), dtype=activationIndices.dtype, device=activationIndices.device)
			stationaryColumnValues = pt.empty((arrayIndexSegmentFirst,), dtype=activationValues.dtype, device=activationValues.device)
			propagatedDendriticMask = dendriticMask
			if(useSANIcolumns or useSANIfeaturesAndColumns):
				if(arrayIndexSegmentLastColumn < arrayIndexSegmentFirst or arrayIndexSegmentLastColumn >= arrayIndexSegmentSoma):
					raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: last column segment index out of range")
				columnMask = dendriticMask & (activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] <= arrayIndexSegmentLastColumn)
				propagatedDendriticMask = dendriticMask & pt.logical_not(columnMask)
				stationaryColumnIndices = activationIndices[:, columnMask]
				stationaryColumnValues = activationValues[columnMask]
			propagatedIndices = activationIndices[:, propagatedDendriticMask].clone()
			propagatedValues = activationValues[propagatedDendriticMask]
			if(propagatedIndices.shape[1] > 0):
				propagatedIndices[inferenceLeakyIntegrateAndFireSegmentDimension] += 1
				propagatedToSomaMask = propagatedIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentSoma
				if(multipleDendriticBranchesBinaryTree):
					propagatedWithinDendritesMask = pt.logical_not(propagatedToSomaMask)
					propagatedIndices[inferenceLeakyIntegrateAndFireBranchDimension, propagatedWithinDendritesMask] = pt.div(propagatedIndices[inferenceLeakyIntegrateAndFireBranchDimension, propagatedWithinDendritesMask], multipleDendriticBranchesBinaryTreeBranchingFactor, rounding_mode="floor")
			somaIndices = activationIndices[:, somaMask].clone()
			somaValues = activationValues[somaMask]
			resultIndices = pt.cat((stationaryColumnIndices, propagatedIndices, somaIndices), dim=1)
			resultValues = pt.cat((stationaryColumnValues, propagatedValues, somaValues), dim=0)
			result = pt.sparse_coo_tensor(resultIndices, resultValues, size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device).coalesce()
	else:
		raise RuntimeError("propagateLeakyIntegrateAndFireActivations error: requires inferenceLeakyIntegrateAndFire")
	return result

def propagateOrderedLeakyIntegrateAndFireActivations(activationSparse):
	result = None
	if(optimiseInferenceSparsePropagation):
		if(not inferenceLeakyIntegrateAndFire or multipleDendriticBranchesBinaryTree or multipleDendriticBranchesNumber <= arrayIndexSegmentFirst or not isinstance(activationSparse, pt.Tensor) or not activationSparse.is_sparse or not activationSparse.is_coalesced() or activationSparse.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activationSparse.sparse_dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activationSparse.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or activationSparse.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError(inferenceSparsePropagationInvalidState)
		indices = activationSparse.indices()
		values = activationSparse.values()
		if(useSANIcolumns or useSANIfeaturesAndColumns):
			if(arrayIndexSegmentLastColumn < arrayIndexSegmentFirst or arrayIndexSegmentLastColumn >= arrayIndexSegmentSoma):
				raise RuntimeError(inferenceSparsePropagationInvalidState)
		#Each branch's stationary columns, moving feature segments and soma form contiguous ordered ranges.
		branchBoundaries = pt.searchsorted(indices[inferenceLeakyIntegrateAndFireBranchDimension].contiguous(), pt.arange(multipleDendriticBranchesNumber+inferenceSparsePropagationStep, dtype=pt.long, device=activationSparse.device)).tolist()
		resultIndices = []
		resultValues = []
		for branchIndex in range(multipleDendriticBranchesNumber):
			branchStart = branchBoundaries[branchIndex]
			branchEnd = branchBoundaries[branchIndex+inferenceSparsePropagationStep]
			segments = indices[inferenceLeakyIntegrateAndFireSegmentDimension, branchStart:branchEnd].contiguous()
			stationaryEnd = branchStart
			if(useSANIcolumns or useSANIfeaturesAndColumns):
				stationaryEnd += int(pt.searchsorted(segments, arrayIndexSegmentLastColumn, right=True).item())
			somaStart = branchStart+int(pt.searchsorted(segments, arrayIndexSegmentSoma).item())
			movingIndices = indices[:, stationaryEnd:somaStart].clone()
			movingIndices[inferenceLeakyIntegrateAndFireSegmentDimension] += inferenceSparsePropagationStep
			moving = pt.sparse_coo_tensor(movingIndices, values[stationaryEnd:somaStart], size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device, is_coalesced=True)
			soma = pt.sparse_coo_tensor(indices[:, somaStart:branchEnd], values[somaStart:branchEnd], size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device, is_coalesced=True)
			if(useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver):
				advanced = sparseDriver.addTensors(moving, soma)
			else:
				advanced = (moving+soma).coalesce()
			#Stationary columns need only a bulk copy, not a sparse merge or coordinate masks on every token.
			resultIndices.extend((indices[:, branchStart:stationaryEnd], advanced.indices()))
			resultValues.extend((values[branchStart:stationaryEnd], advanced.values()))
		result = pt.sparse_coo_tensor(pt.cat(resultIndices, dim=inferenceSparsePropagationEntryDimension), pt.cat(resultValues, dim=inferenceSparsePropagationVectorDimension), size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device, is_coalesced=True)
	else:
		raise RuntimeError(inferenceSparsePropagationInvalidState)
	return result

def advanceLeakyIntegrateAndFireColumnActivations(globalFeatureNeuronsActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire and (useSANIcolumns or useSANIfeaturesAndColumns)):
		if(globalFeatureNeuronsActivation is None or not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivations error: globalFeatureNeuronsActivation must be sparse")
		if(globalFeatureNeuronsActivation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivations error: activation tensor shape is invalid")
		if(arrayIndexSegmentLastColumn < arrayIndexSegmentFirst or arrayIndexSegmentLastColumn >= arrayIndexSegmentSoma):
			raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivations error: last column segment index out of range")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		activationIndices = activationSparse.indices()
		activationValues = activationSparse.values()
		if(activationValues.numel() > 0):
			if(not bool(pt.all(pt.isfinite(activationValues)).item())):
				raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivations error: activation values must be finite")
			if(bool(pt.any(activationValues < 0).item())):
				raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivations error: activation values must be non-negative")
		if(optimiseInferenceSparseColumnAdvance):
			result = advanceOrderedLeakyIntegrateAndFireColumnActivations(activationSparse)
		else:
			segmentIndices = activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension]
			precedingColumnMask = segmentIndices < arrayIndexSegmentLastColumn
			lastColumnMask = segmentIndices == arrayIndexSegmentLastColumn
			remainingMask = segmentIndices > arrayIndexSegmentLastColumn
			advancedColumnIndices = activationIndices[:, precedingColumnMask].clone()
			advancedColumnValues = activationValues[precedingColumnMask]
			if(advancedColumnIndices.shape[1] > 0):
				advancedColumnIndices[inferenceLeakyIntegrateAndFireSegmentDimension] += 1
				if(multipleDendriticBranchesBinaryTree):
					advancedColumnIndices[inferenceLeakyIntegrateAndFireBranchDimension] = pt.div(advancedColumnIndices[inferenceLeakyIntegrateAndFireBranchDimension], multipleDendriticBranchesBinaryTreeBranchingFactor, rounding_mode="floor")
			lastColumnIndices = activationIndices[:, lastColumnMask]
			lastColumnValues = activationValues[lastColumnMask]
			if(inferenceDecrementActivationsLastColumnSegment):
				if(inferenceDecrementActivationsLastColumnSegmentNonlinear):
					lastColumnValues = lastColumnValues*(1.0-inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn)
				else:
					lastColumnValues = pt.clamp(lastColumnValues-inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn, min=0.0)
			remainingIndices = activationIndices[:, remainingMask]
			remainingValues = activationValues[remainingMask]
			resultIndices = pt.cat((advancedColumnIndices, lastColumnIndices, remainingIndices), dim=1)
			resultValues = pt.cat((advancedColumnValues, lastColumnValues, remainingValues), dim=0)
			positiveMask = resultValues > 0
			result = pt.sparse_coo_tensor(resultIndices[:, positiveMask], resultValues[positiveMask], size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device).coalesce()
	else:
		raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivations error: requires inferenceLeakyIntegrateAndFire with column segments")
	return result

def advanceOrderedLeakyIntegrateAndFireColumnActivations(activationSparse):
	result = None
	if(optimiseInferenceSparseColumnAdvance):
		if(not inferenceLeakyIntegrateAndFire or multipleDendriticBranchesBinaryTree or not (useSANIcolumns or useSANIfeaturesAndColumns) or multipleDendriticBranchesNumber <= arrayIndexSegmentFirst or not isinstance(activationSparse, pt.Tensor) or not activationSparse.is_sparse or not activationSparse.is_floating_point() or not activationSparse.is_coalesced() or activationSparse.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activationSparse.sparse_dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activationSparse.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or activationSparse.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError(inferenceSparseColumnAdvanceInvalidState)
		if(arrayIndexSegmentLastColumn < arrayIndexSegmentFirst or arrayIndexSegmentLastColumn >= arrayIndexSegmentSoma or arrayIndexSegmentSoma >= arrayNumberOfSegments):
			raise RuntimeError(inferenceSparseColumnAdvanceInvalidState)
		if(inferenceDecrementActivationsLastColumnSegment):
			if(not isinstance(inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn, (int, float)) or isinstance(inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn, bool) or not math.isfinite(inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn) or inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn < inferenceSparseColumnAdvanceZero or inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn > inferenceSparseColumnAdvanceUnit):
				raise RuntimeError(inferenceSparseColumnAdvanceInvalidDecay)
		indices = activationSparse.indices()
		values = activationSparse.values()
		branches = indices[inferenceLeakyIntegrateAndFireBranchDimension]
		if(branches.numel() > arrayIndexSegmentFirst):
			if(int(branches[arrayIndexSegmentFirst].item()) < arrayIndexSegmentFirst or int(branches[-inferenceSparseColumnAdvanceStep].item()) >= multipleDendriticBranchesNumber):
				raise RuntimeError(inferenceSparseColumnAdvanceInvalidState)
		branchBoundaries = pt.searchsorted(branches.contiguous(), pt.arange(multipleDendriticBranchesNumber+inferenceSparseColumnAdvanceStep, dtype=pt.long, device=activationSparse.device)).tolist()
		resultIndices = []
		resultValues = []
		for branchIndex in range(multipleDendriticBranchesNumber):
			branchStart = branchBoundaries[branchIndex]
			branchEnd = branchBoundaries[branchIndex+inferenceSparseColumnAdvanceStep]
			segments = indices[inferenceLeakyIntegrateAndFireSegmentDimension, branchStart:branchEnd].contiguous()
			if(segments.numel() > arrayIndexSegmentFirst):
				if(int(segments[arrayIndexSegmentFirst].item()) < arrayIndexSegmentFirst or int(segments[-inferenceSparseColumnAdvanceStep].item()) >= arrayNumberOfSegments):
					raise RuntimeError(inferenceSparseColumnAdvanceInvalidState)
			incomingStart = branchStart+int(pt.searchsorted(segments, arrayIndexSegmentLastColumn-inferenceSparseColumnAdvanceStep).item())
			terminalStart = branchStart+int(pt.searchsorted(segments, arrayIndexSegmentLastColumn).item())
			terminalEnd = branchStart+int(pt.searchsorted(segments, arrayIndexSegmentLastColumn, right=True).item())
			advancedIndices = indices[:, branchStart:terminalStart].clone()
			advancedIndices[inferenceLeakyIntegrateAndFireSegmentDimension] += inferenceSparseColumnAdvanceStep
			incomingOffset = incomingStart-branchStart
			terminalValues = values[terminalStart:terminalEnd]
			if(inferenceDecrementActivationsLastColumnSegment):
				if(inferenceDecrementActivationsLastColumnSegmentNonlinear):
					terminalValues = terminalValues*(inferenceSparseColumnAdvanceUnit-inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn)
				else:
					terminalValues = pt.clamp(terminalValues-inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn, min=inferenceSparseColumnAdvanceZero)
			#Only incoming and retained terminal entries can collide; earlier columns and feature/soma ranges remain ordered.
			incoming = pt.sparse_coo_tensor(advancedIndices[:, incomingOffset:], values[incomingStart:terminalStart], size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device, is_coalesced=True)
			terminal = pt.sparse_coo_tensor(indices[:, terminalStart:terminalEnd], terminalValues, size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device, is_coalesced=True)
			if(useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver):
				mergedTerminal = sparseDriver.addTensors(incoming, terminal)
			else:
				mergedTerminal = (incoming+terminal).coalesce()
			resultIndices.extend((advancedIndices[:, :incomingOffset], mergedTerminal.indices(), indices[:, terminalEnd:branchEnd]))
			resultValues.extend((values[branchStart:incomingStart], mergedTerminal.values(), values[terminalEnd:branchEnd]))
		combinedIndices = pt.cat(resultIndices, dim=inferenceSparseColumnAdvanceEntryDimension)
		combinedValues = pt.cat(resultValues, dim=inferenceSparseColumnAdvanceVectorDimension)
		positiveMask = combinedValues > inferenceSparseColumnAdvanceZero
		result = pt.sparse_coo_tensor(combinedIndices[:, positiveMask], combinedValues[positiveMask], size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device, is_coalesced=True)
	else:
		raise RuntimeError(inferenceSparseColumnAdvanceInvalidState)
	return result

def decrementLeakyIntegrateAndFireSomaActivation(globalFeatureNeuronsActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		if(globalFeatureNeuronsActivation is None):
			raise RuntimeError("decrementLeakyIntegrateAndFireSomaActivation error: globalFeatureNeuronsActivation is None")
		if(not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("decrementLeakyIntegrateAndFireSomaActivation error: globalFeatureNeuronsActivation must be sparse")
		if(globalFeatureNeuronsActivation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError("decrementLeakyIntegrateAndFireSomaActivation error: activation tensor shape is invalid")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		if(useGPUCPUhybridCustomSparseTensorDriver and optimiseInferenceSparseSomaDecay and sparseDriver.supportsActivation(activationSparse)):
			rate = 1.0-inferenceDecrementActivationsSomaPerPredictedToken if inferenceDecrementActivationsSomaNonlinear else inferenceDecrementActivationsSomaPerPredictedToken
			result = sparseDriver.decaySoma(activationSparse, arrayIndexSegmentSoma, rate, inferenceDecrementActivationsSomaNonlinear)
		else:
			activationIndices = activationSparse.indices()
			activationValues = activationSparse.values()
			if(activationValues.numel() > 0):
				if(not bool(pt.all(pt.isfinite(activationValues)).item())):
					raise RuntimeError("decrementLeakyIntegrateAndFireSomaActivation error: activation values must be finite")
				if(bool(pt.any(activationValues < 0).item())):
					raise RuntimeError("decrementLeakyIntegrateAndFireSomaActivation error: activation values must be non-negative")
			if(optimiseInferenceSparseSomaDecay):
				combinedActivation = activationSparse
				combinedIndices = activationIndices
				combinedValues = activationValues.clone()
			else:
				somaMask = activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentSoma
				dendriticIndices = activationIndices[:, pt.logical_not(somaMask)]
				dendriticValues = activationValues[pt.logical_not(somaMask)]
				somaIndices = activationIndices[:, somaMask]
				somaValues = activationValues[somaMask]
				combinedIndices = pt.cat((dendriticIndices, somaIndices), dim=1)
				combinedValues = pt.cat((dendriticValues, somaValues), dim=0)
				combinedActivation = pt.sparse_coo_tensor(combinedIndices, combinedValues, size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device).coalesce()
				combinedIndices = combinedActivation.indices()
				combinedValues = combinedActivation.values().clone()
			decrementMask = combinedIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentSoma
			if(inferenceDecrementActivationsSomaNonlinear):
				combinedValues[decrementMask] = combinedValues[decrementMask] * (1.0-inferenceDecrementActivationsSomaPerPredictedToken)
			else:
				combinedValues[decrementMask] = pt.clamp(combinedValues[decrementMask]-inferenceDecrementActivationsSomaPerPredictedToken, min=0.0)
			positiveMask = combinedValues > 0
			if(optimiseInferenceSparseSomaDecay):
				#Changing values and retaining an ordered subset cannot introduce duplicate or unsorted coordinates.
				result = pt.sparse_coo_tensor(combinedIndices[:, positiveMask], combinedValues[positiveMask], size=combinedActivation.size(), dtype=combinedActivation.dtype, device=combinedActivation.device, is_coalesced=True)
			else:
				result = pt.sparse_coo_tensor(combinedIndices[:, positiveMask], combinedValues[positiveMask], size=combinedActivation.size(), dtype=combinedActivation.dtype, device=combinedActivation.device).coalesce()
	else:
		raise RuntimeError("decrementLeakyIntegrateAndFireSomaActivation error: requires inferenceLeakyIntegrateAndFire")
	return result

def resetReviewNeuronActivations(activation, columnIndex, featureIndex):
	result = activation
	if(inferenceReviewPatch2PreserveSelfTransitions or inferenceReviewPatch10LinearNeuronReset):
		if(not inferenceLeakyIntegrateAndFire or activation is None or not activation.is_sparse or activation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank):
			raise RuntimeError(inferenceReviewPatchInvalidResetState)
		if(columnIndex < arrayIndexSegmentFirst or columnIndex >= activation.shape[inferenceLeakyIntegrateAndFireConceptDimension] or featureIndex < arrayIndexSegmentFirst or featureIndex >= activation.shape[inferenceLeakyIntegrateAndFireFeatureDimension]):
			raise RuntimeError(inferenceReviewPatchInvalidResetState)
		if(activation.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or activation.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError(inferenceReviewPatchInvalidResetState)
		activation = activation.coalesce()
		indices = activation.indices()
		useIndexedReset = useGPUCPUhybridCustomSparseTensorDriver and sparseDriver.supportsActivation(activation)
		if(useIndexedReset):
			positions = sparseDriver.findNeuron(activation, columnIndex, featureIndex)
			segments = indices[inferenceLeakyIntegrateAndFireSegmentDimension, positions]
		else:
			segments = indices[inferenceLeakyIntegrateAndFireSegmentDimension]
		resetMask = pt.zeros_like(segments, dtype=pt.bool)
		if(inferenceDeactivateSegmentsUponPrediction):
			resetMask |= segments < arrayIndexSegmentSoma
		if(inferenceDeactivateSomaUponPrediction):
			resetMask |= segments == arrayIndexSegmentSoma
		if(inferenceDeactivateLastColumnSegmentUponPrediction):
			if(not (useSANIcolumns or useSANIfeaturesAndColumns)):
				raise RuntimeError(inferenceReviewPatchInvalidResetSegments)
			resetMask |= segments == arrayIndexSegmentLastColumn
		if(useIndexedReset):
			resetMask = positions[resetMask]
		else:
			resetMask &= (indices[inferenceLeakyIntegrateAndFireConceptDimension] == columnIndex) & (indices[inferenceLeakyIntegrateAndFireFeatureDimension] == featureIndex)
		activation.values()[resetMask] = arrayIndexSegmentFirst
		result = activation
	else:
		raise RuntimeError(inferenceReviewPatchResetDisabled)
	return result

def calculateLeakyIntegrateAndFireSomaActivation(globalFeatureNeuronsActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		somaActivationByBranch = calculateLeakyIntegrateAndFireSomaActivationByBranch(globalFeatureNeuronsActivation)
		result = GIAANNcmn_sparseTensors.reduceSparseBranchMax(somaActivationByBranch)
	else:
		raise RuntimeError("calculateLeakyIntegrateAndFireSomaActivation error: requires inferenceLeakyIntegrateAndFire")
	return result

def calculateLeakyIntegrateAndFireSomaActivationByBranch(globalFeatureNeuronsActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		if(globalFeatureNeuronsActivation is None or not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("calculateLeakyIntegrateAndFireSomaActivationByBranch error: globalFeatureNeuronsActivation must be sparse")
		if(globalFeatureNeuronsActivation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError("calculateLeakyIntegrateAndFireSomaActivationByBranch error: activation tensor shape is invalid")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		activationIndices = activationSparse.indices()
		activationValues = activationSparse.values()
		segmentIndices = activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension]
		somaSignalMask = segmentIndices == arrayIndexSegmentSoma
		if(useSANIcolumns or useSANIfeaturesAndColumns):
			if(arrayIndexSegmentLastColumn < arrayIndexSegmentFirst or arrayIndexSegmentLastColumn >= arrayIndexSegmentSoma):
				raise RuntimeError("calculateLeakyIntegrateAndFireSomaActivationByBranch error: last column segment index out of range")
			somaSignalMask = somaSignalMask | (segmentIndices == arrayIndexSegmentLastColumn)
		somaIndices = pt.stack((activationIndices[inferenceLeakyIntegrateAndFireBranchDimension, somaSignalMask], activationIndices[inferenceLeakyIntegrateAndFireConceptDimension, somaSignalMask], activationIndices[inferenceLeakyIntegrateAndFireFeatureDimension, somaSignalMask]), dim=0)
		somaValues = activationValues[somaSignalMask]
		somaSize = (activationSparse.shape[inferenceLeakyIntegrateAndFireBranchDimension], activationSparse.shape[inferenceLeakyIntegrateAndFireConceptDimension], activationSparse.shape[inferenceLeakyIntegrateAndFireFeatureDimension])
		if(inferenceReviewPatch5BinaryTreeSomaProjection):
			if(multipleDendriticBranchesBinaryTree and useSANIfeaturesAndColumns):
				somaIndices, somaValues = projectReviewTreeColumnSignals(somaIndices, somaValues, segmentIndices[somaSignalMask], somaSize)
		result = pt.sparse_coo_tensor(somaIndices, somaValues, size=somaSize, dtype=activationSparse.dtype, device=activationSparse.device).coalesce()
	else:
		raise RuntimeError("calculateLeakyIntegrateAndFireSomaActivationByBranch error: requires inferenceLeakyIntegrateAndFire")
	return result

def projectReviewTreeColumnSignals(somaIndices, somaValues, signalSegments, somaSize):
	if(inferenceReviewPatch5BinaryTreeSomaProjection):
		if(not (inferenceLeakyIntegrateAndFire and multipleDendriticBranchesBinaryTree and useSANIfeaturesAndColumns)):
			raise RuntimeError(inferenceReviewPatchInvalidTreeProjection)
		columnSignalMask = signalSegments == arrayIndexSegmentLastColumn
		columnSignals = pt.sparse_coo_tensor(somaIndices[:, columnSignalMask], somaValues[columnSignalMask], size=somaSize, dtype=somaValues.dtype, device=somaValues.device).coalesce()
		columnMaximum = GIAANNcmn_sparseTensors.reduceSparseBranchMax(columnSignals).coalesce()
		columnBranches = pt.full_like(columnMaximum.indices()[inferenceLeakyIntegrateAndFireSomaActivationConceptDimension], inferenceLeakyIntegrateAndFireSomaBranchIndex)
		columnIndices = pt.cat((columnBranches.unsqueeze(inferenceReviewPatchSparseCoordinateDimension), columnMaximum.indices()), dim=inferenceReviewPatchVectorDimension)
		somaIndices = pt.cat((somaIndices[:, pt.logical_not(columnSignalMask)], columnIndices), dim=inferenceReviewPatchSparseEntryDimension)
		somaValues = pt.cat((somaValues[pt.logical_not(columnSignalMask)], columnMaximum.values()), dim=inferenceReviewPatchVectorDimension)
	return somaIndices, somaValues

if(inferenceSegmentActivationsBoolean):
	def applySegmentActivationsBooleanFeatureSegmentsOnly(globalFeatureNeuronsActivation):
		featureSegmentStart = arrayNumberOfSegmentsColumnType
		if featureSegmentStart <= 0:
			printe("useSANIfeaturesAndColumns and no feature segments")
		if globalFeatureNeuronsActivation.is_sparse:
			sparseActivation = globalFeatureNeuronsActivation.coalesce()
			if featureSegmentStart >= sparseActivation.size(1):
				printe("feature segments start beyond the last segment")
			indices = sparseActivation.indices()
			values = sparseActivation.values()
			mask = indices[1] >= featureSegmentStart
			if pt.any(mask):
				#entries in feature segments
				values = values.clone()
				values[mask] = (values[mask] > 0).to(values.dtype)
				return pt.sparse_coo_tensor(indices, values, sparseActivation.size(), device=sparseActivation.device)
			else:
				return sparseActivation
		else:
			globalFeatureNeuronsActivation = globalFeatureNeuronsActivation.clone()
			if featureSegmentStart < globalFeatureNeuronsActivation.size(1):
				globalFeatureNeuronsActivation[:, featureSegmentStart:] = (globalFeatureNeuronsActivation[:, featureSegmentStart:] > 0).to(globalFeatureNeuronsActivation.dtype)
			return globalFeatureNeuronsActivation

	def applySegmentActivationsBoolean(globalFeatureNeuronsActivation):
		if(inferenceSegmentActivationsBooleanFeatureSegmentsOnly):
			if(useSANIcolumns):
				return globalFeatureNeuronsActivation
			elif(useSANIfeatures):
				return globalFeatureNeuronsActivation.bool().float()
			elif(useSANIfeaturesAndColumns):
				return applySegmentActivationsBooleanFeatureSegmentsOnly(globalFeatureNeuronsActivation)
		else:
			return globalFeatureNeuronsActivation.bool().float()

def applySequentialActivationDense(globalFeatureNeuronsActivation, featureNeuronsTargetActivation):
	if(multipleDendriticBranchesBinaryTree):
		resultActivation, featureNeuronsTargetActivationApplied = applySequentialActivationDenseBinaryTree(globalFeatureNeuronsActivation, featureNeuronsTargetActivation)
	else:
		globalFeatureNeuronsActivationDense = globalFeatureNeuronsActivation.to_dense()
		featureNeuronsTargetActivationDense = featureNeuronsTargetActivation
		if(featureNeuronsTargetActivationDense.is_sparse):
			featureNeuronsTargetActivationDense = featureNeuronsTargetActivationDense.to_dense()
		featureNeuronsTargetActivationAppliedDense = pt.zeros_like(featureNeuronsTargetActivationDense)
		for branchIndex in range(globalFeatureNeuronsActivationDense.shape[0]):
			branchActivation = globalFeatureNeuronsActivationDense[branchIndex]
			branchTargetActivation = featureNeuronsTargetActivationDense[branchIndex]
			branchTargetActivationApplied = featureNeuronsTargetActivationAppliedDense[branchIndex]
			if(useSANIfeaturesAndColumns):
				featureSegmentsOffset = arrayNumberOfSegmentsColumnType
				assert featureSegmentsOffset >= 0 and featureSegmentsOffset < arrayNumberOfSegments
				previousFeatureChannelActivation = branchActivation[featureSegmentsOffset:arrayNumberOfSegments-1] > 0 if featureSegmentsOffset+1 < arrayNumberOfSegments else None
				if(enforceSequentialActivationFeatureSegmentsOnly):
					branchActivation[:featureSegmentsOffset+1] += branchTargetActivation[:featureSegmentsOffset+1]
					branchTargetActivationApplied[:featureSegmentsOffset+1] = branchTargetActivation[:featureSegmentsOffset+1]
				else:
					if(arrayIndexSegmentInternalColumn < arrayIndexSegmentFirst or arrayIndexSegmentInternalColumn >= featureSegmentsOffset):
						raise RuntimeError("applySequentialActivationDense error: arrayIndexSegmentInternalColumn out of range")
					if(arrayIndexSegmentInternalColumn > arrayIndexSegmentFirst+1):
						previousConceptChannelActivation = branchActivation[arrayIndexSegmentFirst:arrayIndexSegmentInternalColumn-1] > 0
						branchActivation[arrayIndexSegmentFirst+1:arrayIndexSegmentInternalColumn] += branchTargetActivation[arrayIndexSegmentFirst+1:arrayIndexSegmentInternalColumn] * previousConceptChannelActivation
						branchTargetActivationApplied[arrayIndexSegmentFirst+1:arrayIndexSegmentInternalColumn] = branchTargetActivation[arrayIndexSegmentFirst+1:arrayIndexSegmentInternalColumn] * previousConceptChannelActivation
					branchActivation[arrayIndexSegmentFirst] += branchTargetActivation[arrayIndexSegmentFirst]
					branchTargetActivationApplied[arrayIndexSegmentFirst] = branchTargetActivation[arrayIndexSegmentFirst]
					if(arrayIndexSegmentInternalColumn > arrayIndexSegmentFirst):
						branchActivation[arrayIndexSegmentInternalColumn] += branchTargetActivation[arrayIndexSegmentInternalColumn]
						branchTargetActivationApplied[arrayIndexSegmentInternalColumn] = branchTargetActivation[arrayIndexSegmentInternalColumn]
					branchActivation[featureSegmentsOffset] += branchTargetActivation[featureSegmentsOffset]
					branchTargetActivationApplied[featureSegmentsOffset] = branchTargetActivation[featureSegmentsOffset]
				if(previousFeatureChannelActivation is not None):
					branchActivation[featureSegmentsOffset+1:] += branchTargetActivation[featureSegmentsOffset+1:] * previousFeatureChannelActivation
					branchTargetActivationApplied[featureSegmentsOffset+1:] = branchTargetActivation[featureSegmentsOffset+1:] * previousFeatureChannelActivation
			else:
				previousChannelActivation = branchActivation[:-1] > 0
				branchActivation[1:] += branchTargetActivation[1:] * previousChannelActivation
				branchActivation[0] += branchTargetActivation[0]
				branchTargetActivationApplied[1:] = branchTargetActivation[1:] * previousChannelActivation
				branchTargetActivationApplied[0] = branchTargetActivation[0]
			globalFeatureNeuronsActivationDense[branchIndex] = branchActivation
			featureNeuronsTargetActivationAppliedDense[branchIndex] = branchTargetActivationApplied
		resultActivation = globalFeatureNeuronsActivationDense.to_sparse_coo()
		if(featureNeuronsTargetActivation.is_sparse):
			featureNeuronsTargetActivationApplied = featureNeuronsTargetActivationAppliedDense.to_sparse_coo()
		else:
			featureNeuronsTargetActivationApplied = featureNeuronsTargetActivationAppliedDense
	return resultActivation, featureNeuronsTargetActivationApplied

def applySequentialActivationSparse(globalFeatureNeuronsActivation, featureNeuronsTargetActivation):
	resultActivation = globalFeatureNeuronsActivation
	featureNeuronsTargetActivationApplied = featureNeuronsTargetActivation
	if(multipleDendriticBranchesBinaryTree):
		resultActivation, featureNeuronsTargetActivationApplied = applySequentialActivationSparseBinaryTree(globalFeatureNeuronsActivation, featureNeuronsTargetActivation)
	else:
		if(featureNeuronsTargetActivation is None):
			raise RuntimeError("applySequentialActivationSparse: featureNeuronsTargetActivation is None")
		if(not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("applySequentialActivationSparse: globalFeatureNeuronsActivation must be sparse")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		targetSparse = featureNeuronsTargetActivation
		if(not targetSparse.is_sparse):
			targetSparse = targetSparse.to_sparse_coo()
		targetSparse = targetSparse.coalesce()
		if(targetSparse._nnz() == 0):
			featureNeuronsTargetActivationApplied = targetSparse
		else:
			indices = targetSparse.indices()
			values = targetSparse.values()
			segmentIndices = indices[1]
			allowedMask = pt.ones((segmentIndices.shape[0],), dtype=pt.bool, device=segmentIndices.device)
			if(useSANIfeaturesAndColumns):
				featureSegmentStart = arrayNumberOfSegmentsColumnType
				if(featureSegmentStart < 0 or featureSegmentStart >= arrayNumberOfSegments):
					raise RuntimeError("applySequentialActivationSparse: featureSegmentStart out of range")
				if(enforceSequentialActivationFeatureSegmentsOnly):
					requireCheck = segmentIndices > featureSegmentStart
				else:
					if(arrayIndexSegmentInternalColumn < arrayIndexSegmentFirst or arrayIndexSegmentInternalColumn >= featureSegmentStart):
						raise RuntimeError("applySequentialActivationSparse: arrayIndexSegmentInternalColumn out of range")
					requireCheck = (segmentIndices != arrayIndexSegmentFirst) & (segmentIndices != featureSegmentStart) & (segmentIndices != arrayIndexSegmentInternalColumn)
				if(requireCheck.any()):
					checkIndices = pt.nonzero(requireCheck, as_tuple=False).view(-1)
					prevIndices = indices.index_select(1, checkIndices).clone()
					prevIndices[1] = prevIndices[1] - 1
					prevValues = gatherSparseTensorValuesAtIndices(activationSparse, prevIndices, values.dtype)
					allowedMask[checkIndices] = prevValues > 0
			else:
				requireCheck = segmentIndices > 0
				if(requireCheck.any()):
					checkIndices = pt.nonzero(requireCheck, as_tuple=False).view(-1)
					prevIndices = indices.index_select(1, checkIndices).clone()
					prevIndices[1] = prevIndices[1] - 1
					prevValues = gatherSparseTensorValuesAtIndices(activationSparse, prevIndices, values.dtype)
					allowedMask[checkIndices] = prevValues > 0
			if(allowedMask.any()):
				allowedIndices = indices[:, allowedMask]
				allowedValues = values[allowedMask]
				featureNeuronsTargetActivationApplied = pt.sparse_coo_tensor(allowedIndices, allowedValues, size=targetSparse.size(), device=targetSparse.device).coalesce()
			else:
				emptyIndices = pt.empty((indices.shape[0], 0), dtype=indices.dtype, device=indices.device)
				emptyValues = pt.empty((0,), dtype=values.dtype, device=values.device)
				featureNeuronsTargetActivationApplied = pt.sparse_coo_tensor(emptyIndices, emptyValues, size=targetSparse.size(), device=targetSparse.device).coalesce()
		resultActivation = activationSparse + featureNeuronsTargetActivationApplied
		resultActivation = resultActivation.coalesce()
	return resultActivation, featureNeuronsTargetActivationApplied

def applySequentialActivationDenseBinaryTree(globalFeatureNeuronsActivation, featureNeuronsTargetActivation):
	resultActivation = None
	featureNeuronsTargetActivationApplied = None
	if(multipleDendriticBranchesBinaryTree):
		if(globalFeatureNeuronsActivation.dim() != 4 or featureNeuronsTargetActivation.dim() != 4):
			raise RuntimeError("applySequentialActivationDenseBinaryTree error: activation tensors must be rank 4")
		if(globalFeatureNeuronsActivation.shape[0] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[1] != arrayNumberOfSegments or featureNeuronsTargetActivation.shape != globalFeatureNeuronsActivation.shape):
			raise RuntimeError("applySequentialActivationDenseBinaryTree error: activation tensor shapes are invalid")
		if(multipleDendriticBranchesNumber % multipleDendriticBranchesBinaryTreeBranchingFactor != arrayIndexSegmentFirst):
			raise RuntimeError("applySequentialActivationDenseBinaryTree error: branch count is invalid")
		globalFeatureNeuronsActivationDense = globalFeatureNeuronsActivation.to_dense()
		featureNeuronsTargetActivationSparse = featureNeuronsTargetActivation.is_sparse
		featureNeuronsTargetActivationDense = featureNeuronsTargetActivation.to_dense() if featureNeuronsTargetActivationSparse else featureNeuronsTargetActivation
		featureNeuronsTargetActivationAppliedDense = pt.zeros_like(featureNeuronsTargetActivationDense)
		featureNeuronsTargetActivationAppliedDense[:, arrayIndexSegmentFirst] = featureNeuronsTargetActivationDense[:, arrayIndexSegmentFirst]
		if(arrayNumberOfSegments > 1):
			parentBranchCount = multipleDendriticBranchesNumber//multipleDendriticBranchesBinaryTreeBranchingFactor
			previousSegmentActivation = pt.zeros_like(featureNeuronsTargetActivationDense[:, 1:])
			previousSegmentActivation[:parentBranchCount] = (globalFeatureNeuronsActivationDense.reshape(parentBranchCount, multipleDendriticBranchesBinaryTreeBranchingFactor, arrayNumberOfSegments, *globalFeatureNeuronsActivationDense.shape[2:])[:, :, :-1] > 0).any(dim=1)
			branchIndices = pt.arange(multipleDendriticBranchesNumber, dtype=pt.long, device=globalFeatureNeuronsActivationDense.device).unsqueeze(1)
			segmentIndices = pt.arange(1, arrayNumberOfSegments, dtype=pt.long, device=globalFeatureNeuronsActivationDense.device).unsqueeze(0)
			validBranchCounts = multipleDendriticBranchesNumber//pt.pow(pt.full_like(segmentIndices, multipleDendriticBranchesBinaryTreeBranchingFactor), segmentIndices)
			validBranchMask = branchIndices < validBranchCounts
			if(useSANIfeaturesAndColumns and enforceSequentialActivationFeatureSegmentsOnly):
				featureSegmentStart = arrayNumberOfSegmentsColumnType
				if(featureSegmentStart <= arrayIndexSegmentFirst or featureSegmentStart >= arrayNumberOfSegments):
					raise RuntimeError("applySequentialActivationDenseBinaryTree error: featureSegmentStart out of range")
				if(featureSegmentStart > arrayIndexSegmentFirst+1):
					featureNeuronsTargetActivationAppliedDense[:, arrayIndexSegmentFirst+1:featureSegmentStart] = featureNeuronsTargetActivationDense[:, arrayIndexSegmentFirst+1:featureSegmentStart]*validBranchMask[:, :featureSegmentStart-1].view(multipleDendriticBranchesNumber, featureSegmentStart-1, *([1]*(featureNeuronsTargetActivationDense.dim()-2)))
				featureNeuronsTargetActivationAppliedDense[:, featureSegmentStart] = featureNeuronsTargetActivationDense[:, featureSegmentStart]*validBranchMask[:, featureSegmentStart-1].view(multipleDendriticBranchesNumber, *([1]*(featureNeuronsTargetActivationDense.dim()-2)))
				if(featureSegmentStart+1 < arrayNumberOfSegments):
					featureNeuronsTargetActivationAppliedDense[:, featureSegmentStart+1:] = featureNeuronsTargetActivationDense[:, featureSegmentStart+1:]*previousSegmentActivation[:, featureSegmentStart:]*validBranchMask[:, featureSegmentStart:].view(multipleDendriticBranchesNumber, arrayNumberOfSegments-featureSegmentStart-1, *([1]*(featureNeuronsTargetActivationDense.dim()-2)))
			else:
				featureNeuronsTargetActivationAppliedDense[:, 1:] = featureNeuronsTargetActivationDense[:, 1:]*previousSegmentActivation*validBranchMask.view(multipleDendriticBranchesNumber, arrayNumberOfSegments-1, *([1]*(featureNeuronsTargetActivationDense.dim()-2)))
				if(useSANIfeaturesAndColumns):
					featureSegmentStart = arrayNumberOfSegmentsColumnType
					if(featureSegmentStart <= arrayIndexSegmentFirst or featureSegmentStart >= arrayNumberOfSegments):
						raise RuntimeError("applySequentialActivationDenseBinaryTree error: featureSegmentStart out of range")
					if(arrayIndexSegmentInternalColumn < arrayIndexSegmentFirst or arrayIndexSegmentInternalColumn >= featureSegmentStart):
						raise RuntimeError("applySequentialActivationDenseBinaryTree error: arrayIndexSegmentInternalColumn out of range")
					if(arrayIndexSegmentInternalColumn > arrayIndexSegmentFirst):
						featureNeuronsTargetActivationAppliedDense[:, arrayIndexSegmentInternalColumn] = featureNeuronsTargetActivationDense[:, arrayIndexSegmentInternalColumn]*validBranchMask[:, arrayIndexSegmentInternalColumn-1].view(multipleDendriticBranchesNumber, *([1]*(featureNeuronsTargetActivationDense.dim()-2)))
					featureNeuronsTargetActivationAppliedDense[:, featureSegmentStart] = featureNeuronsTargetActivationDense[:, featureSegmentStart]*validBranchMask[:, featureSegmentStart-1].view(multipleDendriticBranchesNumber, *([1]*(featureNeuronsTargetActivationDense.dim()-2)))
		resultActivation = (globalFeatureNeuronsActivationDense + featureNeuronsTargetActivationAppliedDense).to_sparse_coo()
		featureNeuronsTargetActivationApplied = featureNeuronsTargetActivationAppliedDense.to_sparse_coo() if featureNeuronsTargetActivationSparse else featureNeuronsTargetActivationAppliedDense
	else:
		raise RuntimeError("applySequentialActivationDenseBinaryTree error: requires multipleDendriticBranchesBinaryTree")
	return resultActivation, featureNeuronsTargetActivationApplied

def applySequentialActivationSparseBinaryTree(globalFeatureNeuronsActivation, featureNeuronsTargetActivation):
	resultActivation = None
	featureNeuronsTargetActivationApplied = None
	if(multipleDendriticBranchesBinaryTree):
		if(featureNeuronsTargetActivation is None):
			raise RuntimeError("applySequentialActivationSparseBinaryTree error: featureNeuronsTargetActivation is None")
		if(not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("applySequentialActivationSparseBinaryTree error: globalFeatureNeuronsActivation must be sparse")
		if(globalFeatureNeuronsActivation.dim() != 4 or globalFeatureNeuronsActivation.shape[0] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[1] != arrayNumberOfSegments):
			raise RuntimeError("applySequentialActivationSparseBinaryTree error: globalFeatureNeuronsActivation shape is invalid")
		activationSparse = globalFeatureNeuronsActivation.coalesce()
		targetSparse = featureNeuronsTargetActivation.coalesce() if featureNeuronsTargetActivation.is_sparse else featureNeuronsTargetActivation.to_sparse_coo().coalesce()
		if(targetSparse.size() != activationSparse.size()):
			raise RuntimeError("applySequentialActivationSparseBinaryTree error: activation tensor shapes are invalid")
		if(targetSparse._nnz() == arrayIndexSegmentFirst):
			featureNeuronsTargetActivationApplied = targetSparse
		else:
			indices = targetSparse.indices()
			values = targetSparse.values()
			segmentIndices = indices[1]
			if(bool(pt.any(segmentIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(segmentIndices >= arrayNumberOfSegments).item())):
				raise RuntimeError("applySequentialActivationSparseBinaryTree error: target segment index out of range")
			allowedMask = pt.ones((segmentIndices.shape[0],), dtype=pt.bool, device=segmentIndices.device)
			requireCheck = calculateBinaryTreeSequentialActivationRequiredMask(segmentIndices)
			if(requireCheck.any()):
				checkIndices = pt.nonzero(requireCheck, as_tuple=False).view(-1)
				previousIndices = buildBinaryTreePreviousSegmentIndices(indices.index_select(1, checkIndices), targetSparse.size())
				previousValues = gatherSparseTensorValuesAtIndices(activationSparse, previousIndices, values.dtype).view(checkIndices.shape[0], multipleDendriticBranchesBinaryTreeBranchingFactor)
				allowedMask[checkIndices] = pt.any(previousValues > 0, dim=1)
			if(allowedMask.any()):
				featureNeuronsTargetActivationApplied = pt.sparse_coo_tensor(indices[:, allowedMask], values[allowedMask], size=targetSparse.size(), device=targetSparse.device).coalesce()
			else:
				emptyIndices = pt.empty((indices.shape[0], 0), dtype=indices.dtype, device=indices.device)
				emptyValues = pt.empty((0,), dtype=values.dtype, device=values.device)
				featureNeuronsTargetActivationApplied = pt.sparse_coo_tensor(emptyIndices, emptyValues, size=targetSparse.size(), device=targetSparse.device).coalesce()
		resultActivation = (activationSparse + featureNeuronsTargetActivationApplied).coalesce()
	else:
		raise RuntimeError("applySequentialActivationSparseBinaryTree error: requires multipleDendriticBranchesBinaryTree")
	return resultActivation, featureNeuronsTargetActivationApplied

def buildBinaryTreePreviousSegmentIndices(indices, activationSize):
	result = None
	if(multipleDendriticBranchesBinaryTree):
		if(indices.dim() != 2 or indices.shape[0] != len(activationSize) or len(activationSize) != 4):
			raise RuntimeError("buildBinaryTreePreviousSegmentIndices error: indices or activationSize is invalid")
		if(indices.shape[1] == arrayIndexSegmentFirst):
			raise RuntimeError("buildBinaryTreePreviousSegmentIndices error: indices must not be empty")
		if(bool(pt.any(indices[1] <= arrayIndexSegmentFirst).item()) or bool(pt.any(indices[1] >= arrayNumberOfSegments).item())):
			raise RuntimeError("buildBinaryTreePreviousSegmentIndices error: segment indices must be in the non-root range")
		validBranchCounts = multipleDendriticBranchesNumber//pt.pow(pt.full_like(indices[1], multipleDendriticBranchesBinaryTreeBranchingFactor), indices[1])
		if(bool(pt.any(indices[0] < arrayIndexSegmentFirst).item()) or bool(pt.any(indices[0] >= validBranchCounts).item())):
			raise RuntimeError("buildBinaryTreePreviousSegmentIndices error: branch index is invalid for a non-root segment")
		childOffsets = pt.arange(multipleDendriticBranchesBinaryTreeBranchingFactor, dtype=indices.dtype, device=indices.device)
		result = indices.repeat_interleave(multipleDendriticBranchesBinaryTreeBranchingFactor, dim=1)
		result[0] = (indices[0].unsqueeze(1)*multipleDendriticBranchesBinaryTreeBranchingFactor + childOffsets.unsqueeze(0)).reshape(-1)
		result[1] = result[1] - 1
	else:
		raise RuntimeError("buildBinaryTreePreviousSegmentIndices error: requires multipleDendriticBranchesBinaryTree")
	return result

def calculateBinaryTreeSequentialActivationRequiredMask(segmentIndices):
	result = None
	featureSegmentStart = None
	if(multipleDendriticBranchesBinaryTree):
		if(not pt.is_tensor(segmentIndices) or segmentIndices.dim() != 1):
			raise RuntimeError("calculateBinaryTreeSequentialActivationRequiredMask error: segmentIndices must be a rank 1 tensor")
		if(bool(pt.any(segmentIndices < arrayIndexSegmentFirst).item()) or bool(pt.any(segmentIndices >= arrayNumberOfSegments).item())):
			raise RuntimeError("calculateBinaryTreeSequentialActivationRequiredMask error: segment index out of range")
		result = segmentIndices > arrayIndexSegmentFirst
		if(useSANIfeaturesAndColumns):
			featureSegmentStart = arrayNumberOfSegmentsColumnType
			if(featureSegmentStart <= arrayIndexSegmentFirst or featureSegmentStart >= arrayNumberOfSegments):
				raise RuntimeError("calculateBinaryTreeSequentialActivationRequiredMask error: featureSegmentStart out of range")
			if(enforceSequentialActivationFeatureSegmentsOnly):
				result = segmentIndices > featureSegmentStart
			else:
				if(arrayIndexSegmentInternalColumn < arrayIndexSegmentFirst or arrayIndexSegmentInternalColumn >= featureSegmentStart):
					raise RuntimeError("calculateBinaryTreeSequentialActivationRequiredMask error: arrayIndexSegmentInternalColumn out of range")
				result = result & (segmentIndices != featureSegmentStart) & (segmentIndices != arrayIndexSegmentInternalColumn)
	else:
		raise RuntimeError("calculateBinaryTreeSequentialActivationRequiredMask error: requires multipleDendriticBranchesBinaryTree")
	return result

def calculateSequenceColumnIndex(conceptMask, sequenceWordIndex):
	result = None
	if(conceptMask is None):
		raise RuntimeError("calculateSequenceColumnIndex: conceptMask is None")
	if(sequenceWordIndex < 0 or sequenceWordIndex >= conceptMask.shape[0]):
		raise RuntimeError("calculateSequenceColumnIndex: sequenceWordIndex out of range")
	sequenceColumnIndexTensor = pt.sum(conceptMask[:sequenceWordIndex+1].to(pt.long))
	result = int(sequenceColumnIndexTensor.item())
	return result

def buildSparseIndexKeys(indices, size):
	if(indices.dim() != 2):
		raise RuntimeError("buildSparseIndexKeys: indices must be 2D")
	if(len(size) != indices.shape[0]):
		raise RuntimeError("buildSparseIndexKeys: size mismatch")
	strides = pt.tensor([size[1]*size[2]*size[3], size[2]*size[3], size[3], 1], dtype=pt.long, device=indices.device)
	keys = (indices * strides.unsqueeze(1)).sum(dim=0)
	return keys

def gatherSparseTensorValuesAtIndices(tensor, indices, dtype):
	result = None
	if((useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver) and tensor is not None and tensor.dim() == gpuCustomSparseTensorDriverActivationRank):
		result = sparseDriver.gatherCanonical(tensor, indices, dtype)
	if(result is None):
		result = gatherSparseTensorValuesAtIndicesReference(tensor, indices, dtype)
	return result

def gatherSparseTensorValuesAtIndicesReference(tensor, indices, dtype):
	result = None
	if(tensor is None):
		result = pt.zeros((indices.shape[1],), dtype=dtype, device=indices.device)
	else:
		if(not tensor.is_sparse):
			result = tensor[indices[0], indices[1], indices[2], indices[3]].to(dtype)
		else:
			tensor = tensor.coalesce()
			if(tensor._nnz() == 0):
				result = pt.zeros((indices.shape[1],), dtype=dtype, device=indices.device)
			else:
				size = tensor.size()
				if(len(size) != indices.shape[0]):
					raise RuntimeError("gatherSparseTensorValuesAtIndices: tensor/index size mismatch")
				tensorKeys = buildSparseIndexKeys(tensor.indices(), size)
				queryKeys = buildSparseIndexKeys(indices, size)
				sortedTensorKeys, sortOrder = pt.sort(tensorKeys)
				sortedTensorValues = tensor.values().index_select(0, sortOrder)
				positions = pt.searchsorted(sortedTensorKeys, queryKeys)
				valid = positions < sortedTensorKeys.shape[0]
				safePositions = positions.clamp(max=sortedTensorKeys.shape[0]-1)
				matches = valid & (sortedTensorKeys[safePositions] == queryKeys)
				result = pt.zeros((queryKeys.shape[0],), dtype=sortedTensorValues.dtype, device=sortedTensorValues.device)
				if(matches.any()):
					result[matches] = sortedTensorValues.index_select(0, safePositions[matches])
				if(result.dtype != dtype):
					result = result.to(dtype)
	return result

def gatherSparseTensorPresenceAtIndices(tensor, indices):
	result = None
	if(tensor is None):
		raise RuntimeError("gatherSparseTensorPresenceAtIndices: tensor is None")
	else:
		if(not tensor.is_sparse):
			result = pt.ones((indices.shape[1],), dtype=pt.bool, device=indices.device)
		else:
			tensor = tensor.coalesce()
			if(tensor._nnz() == 0):
				result = pt.zeros((indices.shape[1],), dtype=pt.bool, device=indices.device)
			else:
				size = tensor.size()
				if(len(size) != indices.shape[0]):
					raise RuntimeError("gatherSparseTensorPresenceAtIndices: tensor/index size mismatch")
				tensorKeys = buildSparseIndexKeys(tensor.indices(), size)
				queryKeys = buildSparseIndexKeys(indices, size)
				sortedTensorKeys = pt.sort(tensorKeys).values
				positions = pt.searchsorted(sortedTensorKeys, queryKeys)
				valid = positions < sortedTensorKeys.shape[0]
				safePositions = positions.clamp(max=sortedTensorKeys.shape[0]-1)
				result = valid & (sortedTensorKeys[safePositions] == queryKeys)
	return result

def replaceSparseTensorValuesAtIndices(sparseTensor, updateIndices, updateValues):
	result = sparseTensor
	if(sparseTensor is None):
		raise RuntimeError("replaceSparseTensorValuesAtIndices: sparseTensor is None")
	if(updateIndices is None):
		result = sparseTensor
	else:
		if(updateIndices.numel() == 0):
			result = sparseTensor
		else:
			sparseTensor = sparseTensor.coalesce()
			updateIndices = updateIndices.to(sparseTensor.device)
			updateValues = updateValues.to(sparseTensor.device)
			if(updateValues.dtype != sparseTensor.values().dtype):
				updateValues = updateValues.to(sparseTensor.values().dtype)
			size = sparseTensor.size()
			if(len(size) != updateIndices.shape[0]):
				raise RuntimeError("replaceSparseTensorValuesAtIndices: updateIndices size mismatch")
			existingIndices = sparseTensor.indices()
			existingValues = sparseTensor.values()
			if(existingIndices.numel() == 0):
				newIndices = updateIndices
				newValues = updateValues
			else:
				existingKeys = buildSparseIndexKeys(existingIndices, size)
				updateKeys = buildSparseIndexKeys(updateIndices, size)
				sortedUpdateKeys, updateOrder = pt.sort(updateKeys)
				positions = pt.searchsorted(sortedUpdateKeys, existingKeys)
				valid = positions < sortedUpdateKeys.shape[0]
				safePositions = positions.clamp(max=sortedUpdateKeys.shape[0]-1)
				matches = valid & (sortedUpdateKeys[safePositions] == existingKeys)
				keepMask = ~matches
				newIndices = pt.cat([existingIndices[:, keepMask], updateIndices], dim=1)
				newValues = pt.cat([existingValues[keepMask], updateValues], dim=0)
			result = pt.sparse_coo_tensor(newIndices, newValues, size=size, device=sparseTensor.device).coalesce()
	return result

def buildSegmentTimeValues(segmentIndices, sequenceWordIndex, sequenceColumnIndex, dtype, device):
	result = None
	if(useSANIfeaturesAndColumns):
		if(sequenceColumnIndex is None):
			raise RuntimeError("buildSegmentTimeValues: sequenceColumnIndex is required for column segments")
		if(sequenceWordIndex < 0):
			raise RuntimeError("buildSegmentTimeValues: sequenceWordIndex must be >= 0 for source time")
		if(sequenceColumnIndex < 0):
			raise RuntimeError("buildSegmentTimeValues: sequenceColumnIndex must be >= 0 for source time")
		result = pt.zeros_like(segmentIndices, dtype=dtype, device=device)
		featureMask = segmentIndices >= arrayNumberOfSegmentsColumnType
		if(featureMask.any()):
			result[featureMask] = float(sequenceWordIndex)
		if((~featureMask).any()):
			result[~featureMask] = float(sequenceColumnIndex)
	elif(useSANIfeatures):
		if(sequenceWordIndex < 0):
			raise RuntimeError("buildSegmentTimeValues: sequenceWordIndex must be >= 0 for source time")
		result = pt.full_like(segmentIndices, float(sequenceWordIndex), dtype=dtype, device=device)
	elif(useSANIcolumns):
		if(sequenceColumnIndex is None):
			raise RuntimeError("buildSegmentTimeValues: sequenceColumnIndex is required for column segments")
		if(sequenceColumnIndex < 0):
			raise RuntimeError("buildSegmentTimeValues: sequenceColumnIndex must be >= 0 for source time")
		result = pt.full_like(segmentIndices, float(sequenceColumnIndex), dtype=dtype, device=device)
	else:
		raise RuntimeError("buildSegmentTimeValues: useSANI feature mode not configured")
	return result

def computeTimePenaltyForSegmentGroup(segmentIndices, storedTimes, currentTimeValue, numberSegments, segmentIndexOffset, positionsPerSegment=1, includeInternal=False):
	if(type(positionsPerSegment) is not int or positionsPerSegment <= 0):
		raise ValueError(f"{positionsPerSegment=}")
	localSegmentIndex = (segmentIndices - segmentIndexOffset).to(storedTimes.dtype)
	offsetValues = (float(numberSegments) - localSegmentIndex)
	currentTimeValues = pt.full_like(storedTimes, float(currentTimeValue))
	if(positionsPerSegment > 1):
		age = currentTimeValues - storedTimes
		firstOffset = (offsetValues - 1) * positionsPerSegment + int(not includeInternal)
		lastOffset = firstOffset + positionsPerSegment - 1
		penaltyValues = (firstOffset - age).clamp(min=0) + (age - lastOffset).clamp(min=0)
	else:
		penaltyValues = pt.abs(currentTimeValues - storedTimes - offsetValues)
	return penaltyValues

def computeTimePenaltyForSegments(segmentIndices, storedTimes, sequenceWordIndex, sequenceColumnIndex):
	result = pt.zeros_like(storedTimes)
	if(useSANIfeaturesAndColumns):
		if(sequenceColumnIndex is None):
			raise RuntimeError("computeTimePenaltyForSegments: sequenceColumnIndex is required for column segments")
		featureMask = segmentIndices >= arrayNumberOfSegmentsColumnType
		columnMask = ~featureMask
		if(featureMask.any()):
			result[featureMask] = computeTimePenaltyForSegmentGroup(segmentIndices[featureMask], storedTimes[featureMask], sequenceWordIndex, arrayNumberOfSegmentsFeatureType, arrayNumberOfSegmentsColumnType, segmentDistances.featuresPerSegment)
		if(columnMask.any()):
			result[columnMask] = computeTimePenaltyForSegmentGroup(segmentIndices[columnMask], storedTimes[columnMask], sequenceColumnIndex, arrayNumberOfSegmentsColumnType, 0, segmentDistances.columnsPerSegment, useSANIfeaturesAndColumnsInternal)
	elif(useSANIfeatures):
		result = computeTimePenaltyForSegmentGroup(segmentIndices, storedTimes, sequenceWordIndex, arrayNumberOfSegments, 0, segmentDistances.featuresPerSegment)
	elif(useSANIcolumns):
		if(sequenceColumnIndex is None):
			raise RuntimeError("computeTimePenaltyForSegments: sequenceColumnIndex is required for column segments")
		result = computeTimePenaltyForSegmentGroup(segmentIndices, storedTimes, sequenceColumnIndex, arrayNumberOfSegments, 0, segmentDistances.columnsPerSegment, True)
	else:
		raise RuntimeError("computeTimePenaltyForSegments: useSANI feature mode not configured")
	return result

def applyExactTimeActivationConstraint(featureNeuronsTargetActivation, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex):
	result = featureNeuronsTargetActivation
	if(inferenceUseNeuronFeaturePropertiesTimeExact):
		if(not inferenceUseNeuronFeaturePropertiesTime):
			raise RuntimeError("applyExactTimeActivationConstraint: inferenceUseNeuronFeaturePropertiesTime is required")
		if(not useSANI):
			raise RuntimeError("applyExactTimeActivationConstraint: useSANI is required")
		if(globalFeatureNeuronsTime is None):
			raise RuntimeError("applyExactTimeActivationConstraint: globalFeatureNeuronsTime is None")
		activationSparse = featureNeuronsTargetActivation
		wasDense = False
		if(not activationSparse.is_sparse):
			activationSparse = activationSparse.to_sparse_coo()
			wasDense = True
		activationSparse = activationSparse.coalesce()
		if(activationSparse._nnz() == 0):
			result = activationSparse
		else:
			indices = activationSparse.indices()
			values = activationSparse.values()
			segmentIndices = indices[1]
			if(multipleDendriticBranchesBinaryTree):
				requiresCheck = calculateBinaryTreeSequentialActivationRequiredMask(segmentIndices)
			else:
				requiresCheck = pt.zeros((segmentIndices.shape[0],), dtype=pt.bool, device=segmentIndices.device)
				if(useSANIfeaturesAndColumns):
					featureMask = segmentIndices >= arrayNumberOfSegmentsColumnType
					columnMask = ~featureMask
					if(enforceSequentialActivationFeatureSegmentsOnly):
						if(featureMask.any()):
							requiresCheck = requiresCheck | (featureMask & (segmentIndices > arrayNumberOfSegmentsColumnType))
					else:
						if(columnMask.any()):
							if(arrayIndexSegmentInternalColumn < arrayIndexSegmentFirst or arrayIndexSegmentInternalColumn >= arrayNumberOfSegmentsColumnType):
								raise RuntimeError("applyExactTimeActivationConstraint: arrayIndexSegmentInternalColumn out of range")
							requiresCheck = requiresCheck | (columnMask & (segmentIndices > arrayIndexSegmentFirst) & (segmentIndices != arrayIndexSegmentInternalColumn))
						if(featureMask.any()):
							requiresCheck = requiresCheck | (featureMask & (segmentIndices > arrayNumberOfSegmentsColumnType))
				else:
					requiresCheck = segmentIndices > 0
			allowedMask = pt.ones((segmentIndices.shape[0],), dtype=pt.bool, device=segmentIndices.device)
			if(requiresCheck.any()):
				checkIndices = pt.nonzero(requiresCheck, as_tuple=False).view(-1)
				localSegmentIndices = segmentIndices.index_select(0, checkIndices)
				if(multipleDendriticBranchesBinaryTree):
					previousIndices = buildBinaryTreePreviousSegmentIndices(indices.index_select(1, checkIndices), activationSparse.size())
					previousStoredTimes = gatherSparseTensorValuesAtIndices(globalFeatureNeuronsTime, previousIndices, values.dtype).view(checkIndices.shape[0], multipleDendriticBranchesBinaryTreeBranchingFactor)
					previousStoredTimesExist = gatherSparseTensorPresenceAtIndices(globalFeatureNeuronsTime, previousIndices).view(checkIndices.shape[0], multipleDendriticBranchesBinaryTreeBranchingFactor)
					currentTimeValues = pt.zeros((checkIndices.shape[0],), dtype=values.dtype, device=values.device)
					if(useSANIfeaturesAndColumns):
						featureMaskCheck = localSegmentIndices >= arrayNumberOfSegmentsColumnType
						if(featureMaskCheck.any()):
							currentTimeValues[featureMaskCheck] = float(sequenceWordIndex)
						if((~featureMaskCheck).any()):
							if(sequenceColumnIndex is None):
								raise RuntimeError("applyExactTimeActivationConstraint: sequenceColumnIndex is required for column segments")
							currentTimeValues[~featureMaskCheck] = float(sequenceColumnIndex)
					elif(useSANIfeatures):
						currentTimeValues = pt.full_like(currentTimeValues, float(sequenceWordIndex))
					elif(useSANIcolumns):
						if(sequenceColumnIndex is None):
							raise RuntimeError("applyExactTimeActivationConstraint: sequenceColumnIndex is required for column segments")
						currentTimeValues = pt.full_like(currentTimeValues, float(sequenceColumnIndex))
					else:
						raise RuntimeError("applyExactTimeActivationConstraint: useSANI feature mode not configured")
					allowedMask[checkIndices] = pt.any(previousStoredTimesExist & ((currentTimeValues.unsqueeze(1) - previousStoredTimes) == 1), dim=1)
				else:
					prevIndices = indices.index_select(1, checkIndices).clone()
					prevSegmentIndices = localSegmentIndices - 1
					prevIndices[1] = prevSegmentIndices
					prevStoredTimes = gatherSparseTensorValuesAtIndices(globalFeatureNeuronsTime, prevIndices, values.dtype)
					prevStoredTimesExist = gatherSparseTensorPresenceAtIndices(globalFeatureNeuronsTime, prevIndices)
					currentTimeValues = pt.zeros_like(prevStoredTimes)
					if(useSANIfeaturesAndColumns):
						featureMaskCheck = localSegmentIndices >= arrayNumberOfSegmentsColumnType
						if(featureMaskCheck.any()):
							currentTimeValues[featureMaskCheck] = float(sequenceWordIndex)
						if((~featureMaskCheck).any()):
							if(sequenceColumnIndex is None):
								raise RuntimeError("applyExactTimeActivationConstraint: sequenceColumnIndex is required for column segments")
							currentTimeValues[~featureMaskCheck] = float(sequenceColumnIndex)
					elif(useSANIfeatures):
						currentTimeValues = pt.full_like(prevStoredTimes, float(sequenceWordIndex))
					elif(useSANIcolumns):
						if(sequenceColumnIndex is None):
							raise RuntimeError("applyExactTimeActivationConstraint: sequenceColumnIndex is required for column segments")
						currentTimeValues = pt.full_like(prevStoredTimes, float(sequenceColumnIndex))
					else:
						raise RuntimeError("applyExactTimeActivationConstraint: useSANI feature mode not configured")
					allowedMask[checkIndices] = prevStoredTimesExist & ((currentTimeValues - prevStoredTimes) == 1)
			keepIndices = pt.nonzero(allowedMask, as_tuple=False).view(-1)
			if(keepIndices.numel() == 0):
				emptyIndices = pt.empty((indices.shape[0], 0), dtype=indices.dtype, device=indices.device)
				emptyValues = pt.empty((0,), dtype=values.dtype, device=values.device)
				result = pt.sparse_coo_tensor(emptyIndices, emptyValues, size=activationSparse.size(), device=activationSparse.device).coalesce()
			else:
				keptIndices = indices.index_select(1, keepIndices)
				keptValues = values.index_select(0, keepIndices)
				result = pt.sparse_coo_tensor(keptIndices, keptValues, size=activationSparse.size(), device=activationSparse.device).coalesce()
		if(wasDense):
			result = result.to_dense()
	return result

def applyTimeBasedActivationModifier(globalFeatureNeuronsActivation, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex):
	result = globalFeatureNeuronsActivation
	if(inferenceUseNeuronFeaturePropertiesTime):
		if(not useSANI):
			raise RuntimeError("applyTimeBasedActivationModifier: useSANI is required")
		if(globalFeatureNeuronsTime is None):
			raise RuntimeError("applyTimeBasedActivationModifier: globalFeatureNeuronsTime is None")
		activationSparse = globalFeatureNeuronsActivation
		if(not activationSparse.is_sparse):
			activationSparse = activationSparse.to_sparse_coo()
		activationSparse = activationSparse.coalesce()
		if(inferenceUseNeuronFeaturePropertiesTimeExact):
			# spec step (b): skipped when inferenceUseNeuronFeaturePropertiesTimeExact is enabled.
			result = activationSparse
		elif(activationSparse._nnz() == 0):
			result = activationSparse
		else:
			indices = activationSparse.indices()
			values = activationSparse.values()
			storedTimes = gatherSparseTensorValuesAtIndices(globalFeatureNeuronsTime, indices, values.dtype)
			segmentIndices = indices[1]
			penaltyValues = computeTimePenaltyForSegments(segmentIndices, storedTimes, sequenceWordIndex, sequenceColumnIndex)
			if(inferenceSegmentTimingMultipicativeBias):
				biasFactorValues = pt.full_like(values, inferenceSegmentTimingMultipicativeBiasFactor)
				modifiedValues = values*pt.pow(biasFactorValues, penaltyValues)
			else:
				modifiedValues = values - penaltyValues
			result = pt.sparse_coo_tensor(indices, modifiedValues, size=activationSparse.size(), device=activationSparse.device).coalesce()
	return result

def updateTimeValuesFromActivation(globalFeatureNeuronsTime, featureNeuronsTargetActivation, sequenceWordIndex, sequenceColumnIndex):
	result = globalFeatureNeuronsTime
	if(inferenceUseNeuronFeaturePropertiesTime):
		if(not useSANI):
			raise RuntimeError("updateTimeValuesFromActivation: useSANI is required")
		if(globalFeatureNeuronsTime is None):
			raise RuntimeError("updateTimeValuesFromActivation: globalFeatureNeuronsTime is None")
		if(featureNeuronsTargetActivation is None):
			result = globalFeatureNeuronsTime
		else:
			activationSparse = featureNeuronsTargetActivation
			if(not activationSparse.is_sparse):
				activationSparse = activationSparse.to_sparse_coo()
			activationSparse = activationSparse.coalesce()
			if(activationSparse._nnz() == 0):
				result = globalFeatureNeuronsTime
			else:
				updateIndices = activationSparse.indices()
				segmentIndices = updateIndices[1]
				updateValues = buildSegmentTimeValues(segmentIndices, sequenceWordIndex, sequenceColumnIndex, globalFeatureNeuronsTime.dtype, activationSparse.device)
				# spec step (a): store last timeValue for activated segments during each prediction step.
				result = replaceSparseTensorValuesAtIndices(globalFeatureNeuronsTime, updateIndices, updateValues)
	return result


#first dim cs1 restricted to a single token
def processFeaturesActivePredictSingle(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, sequenceObservedColumnsPrediction, sourceColumnIndex, sourceFeatureIndex, globalFeatureNeuronsTime=None, sequenceWordIndex=None, sequenceColumnIndex=None, reviewSourceActivationState=None):
	if(0 not in sequenceObservedColumnsPrediction.observedColumnsSequenceWordIndexDict):
		raise RuntimeError("processFeaturesActivePredictSingle error: missing observed column sequence index 0")
	observedColumn = sequenceObservedColumnsPrediction.observedColumnsSequenceWordIndexDict[0]
	connectionDevice = globalFeatureNeuronsActivation.device
	featureConnections = observedColumn.prepareFeatureConnectionsForSourceFeature(sourceFeatureIndex, targetDevice=connectionDevice, createMissing=False)
	if(inferenceReviewPatch2PreserveSelfTransitions):
		result = processFeaturesActivePredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureConnections, sourceColumnIndex, sourceFeatureIndex, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
	else:
		result = processFeaturesActivePredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureConnections, sourceColumnIndex, sourceFeatureIndex, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex)
	return result

def processFeaturesActivePredictSingleEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, sequenceObservedColumnsPrediction, sourceColumnIndex, sourceFeatureIndex, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime=None, sequenceWordIndex=None, sequenceColumnIndex=None, reviewSourceActivationState=None):
	result = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		if(0 not in sequenceObservedColumnsPrediction.observedColumnsSequenceWordIndexDict):
			raise RuntimeError("processFeaturesActivePredictSingleEnforceLastSegment error: missing observed column sequence index 0")
		observedColumn = sequenceObservedColumnsPrediction.observedColumnsSequenceWordIndexDict[0]
		connectionDevice = globalFeatureNeuronsActivation.device
		featureConnections = observedColumn.prepareFeatureConnectionsForSourceFeature(sourceFeatureIndex, targetDevice=connectionDevice, createMissing=False)
		if(inferenceReviewPatch2PreserveSelfTransitions):
			result = processFeaturesActivePredictEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureConnections, sourceColumnIndex, sourceFeatureIndex, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
		else:
			result = processFeaturesActivePredictEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureConnections, sourceColumnIndex, sourceFeatureIndex, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex)
	else:
		raise RuntimeError("processFeaturesActivePredictSingleEnforceLastSegment error: requires inferenceLeakyIntegrateAndFire enforceLastSegmentMustBeActive")
	return result

def calculateFeatureNeuronSourceActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		result = calculateFeatureNeuronSourceActivationPredictLeakyIntegrateAndFire(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex)
	elif(multipleDendriticBranchesBinaryTree):
		result = calculateFeatureNeuronSourceActivationPredictBinaryTree(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex)
	else:
		result = calculateFeatureNeuronSourceActivationPredictNonBinary(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex)
	return result

def calculateFeatureNeuronSourceActivationPredictLeakyIntegrateAndFire(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex):
	result = None
	if(inferenceLeakyIntegrateAndFire):
		sourceColumnIndex = int(sourceColumnIndex)
		sourceFeatureIndex = int(sourceFeatureIndex)
		if(sourceColumnIndex < arrayIndexSegmentFirst or sourceColumnIndex >= globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireConceptDimension] or sourceFeatureIndex < arrayIndexSegmentFirst or sourceFeatureIndex >= globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireFeatureDimension]):
			raise RuntimeError("calculateFeatureNeuronSourceActivationPredictLeakyIntegrateAndFire error: source neuron index out of range")
		if(useGPUCPUhybridCustomSparseTensorDriver and inferenceReviewPatch9LocalSourceActivation and multipleDendriticBranchesNumber == 1 and not multipleDendriticBranchesBinaryTree and sparseDriver.supportsActivation(globalFeatureNeuronsActivation) and globalFeatureNeuronsActivation.shape[:2] == (multipleDendriticBranchesNumber, arrayNumberOfSegments) and (not (useSANIcolumns or useSANIfeaturesAndColumns) or arrayIndexSegmentFirst <= arrayIndexSegmentLastColumn < arrayIndexSegmentSoma)):
			positions = sparseDriver.findNeuron(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex)
			segments = globalFeatureNeuronsActivation.indices()[inferenceLeakyIntegrateAndFireSegmentDimension, positions]
			selected = segments == arrayIndexSegmentSoma
			if(useSANIcolumns or useSANIfeaturesAndColumns):
				selected |= segments == arrayIndexSegmentLastColumn
			sourceActivation = globalFeatureNeuronsActivation.values()[positions[selected]].sum()
			result = (sourceActivation >= inferenceLeakyIntegrateAndFireSomaActivationThreshold).to(globalFeatureNeuronsActivation.dtype)
		else:
			if(inferenceReviewPatch9LocalSourceActivation):
				sourceSparse = globalFeatureNeuronsActivation.coalesce()
				sourceIndices = sourceSparse.indices()
				if(useGPUCPUhybridCustomSparseTensorDriver and sparseDriver.supportsActivation(sourceSparse)):
					sourceMask = sparseDriver.findNeuron(sourceSparse, sourceColumnIndex, sourceFeatureIndex)
				else:
					sourceMask = (sourceIndices[inferenceLeakyIntegrateAndFireConceptDimension] == sourceColumnIndex) & (sourceIndices[inferenceLeakyIntegrateAndFireFeatureDimension] == sourceFeatureIndex)
				sourceSparse = pt.sparse_coo_tensor(sourceIndices[:, sourceMask], sourceSparse.values()[sourceMask], size=sourceSparse.size(), dtype=sourceSparse.dtype, device=sourceSparse.device).coalesce()
				somaActivation = calculateLeakyIntegrateAndFireSomaActivation(sourceSparse)
			else:
				somaActivation = calculateLeakyIntegrateAndFireSomaActivation(globalFeatureNeuronsActivation)
			somaActivation = somaActivation.coalesce()
			somaIndices = somaActivation.indices()
			somaValues = somaActivation.values()
			sourceMask = (somaIndices[inferenceLeakyIntegrateAndFireSomaActivationConceptDimension] == sourceColumnIndex) & (somaIndices[inferenceLeakyIntegrateAndFireSomaActivationFeatureDimension] == sourceFeatureIndex)
			sourceActivation = pt.zeros((), dtype=somaActivation.dtype, device=somaActivation.device)
			if(sourceMask.any()):
				sourceActivation = somaValues[sourceMask].sum()
			result = (sourceActivation >= inferenceLeakyIntegrateAndFireSomaActivationThreshold).to(somaActivation.dtype)
	else:
		raise RuntimeError("calculateFeatureNeuronSourceActivationPredictLeakyIntegrateAndFire error: requires inferenceLeakyIntegrateAndFire")
	return result

def calculateFeatureNeuronSourceActivationPredictBinaryTree(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex):
	result = None
	if(multipleDendriticBranchesBinaryTree):
		if(globalFeatureNeuronsActivation is None):
			raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: globalFeatureNeuronsActivation is None")
		if(globalFeatureNeuronsActivation.dim() != 4 or globalFeatureNeuronsActivation.shape[0] != multipleDendriticBranchesNumber or globalFeatureNeuronsActivation.shape[1] != arrayNumberOfSegments):
			raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: globalFeatureNeuronsActivation shape is invalid")
		sourceColumnIndex = int(sourceColumnIndex)
		sourceFeatureIndex = int(sourceFeatureIndex)
		if(sourceColumnIndex < arrayIndexSegmentFirst or sourceColumnIndex >= globalFeatureNeuronsActivation.shape[2] or sourceFeatureIndex < arrayIndexSegmentFirst or sourceFeatureIndex >= globalFeatureNeuronsActivation.shape[3]):
			raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: source neuron index out of range")
		activationSparse = globalFeatureNeuronsActivation.coalesce() if globalFeatureNeuronsActivation.is_sparse else globalFeatureNeuronsActivation.to_sparse_coo().coalesce()
		activationIndices = activationSparse.indices()
		activationValues = activationSparse.values()
		sourceMask = (activationIndices[2] == sourceColumnIndex) & (activationIndices[3] == sourceFeatureIndex)
		if(not sourceMask.any()):
			result = pt.zeros((), dtype=activationValues.dtype, device=activationValues.device)
		else:
			sourceActivationSparse = pt.sparse_coo_tensor(activationIndices[:, sourceMask], activationValues[sourceMask], size=activationSparse.size(), dtype=activationSparse.dtype, device=activationSparse.device).coalesce()
			segmentActivations = []
			for segmentIndex in range(arrayNumberOfSegments):
				segmentActivations.append(GIAANNcmn_sparseTensors.projectBinaryTreeSegmentActivation(sourceActivationSparse, segmentIndex))
			combinedIndices = pt.empty((activationSparse.dim()-1, arrayIndexSegmentFirst), dtype=pt.long, device=activationSparse.device)
			combinedValues = pt.empty((arrayIndexSegmentFirst,), dtype=activationSparse.dtype, device=activationSparse.device)
			if(len(segmentActivations) > arrayIndexSegmentFirst):
				combinedIndices = pt.cat([segmentActivation.indices() for segmentActivation in segmentActivations], dim=1)
				combinedValues = pt.cat([segmentActivation.values() for segmentActivation in segmentActivations], dim=0)
			featureNeuronsActive = pt.sparse_coo_tensor(combinedIndices, combinedValues, size=(multipleDendriticBranchesNumber, *activationSparse.size()[2:]), dtype=activationSparse.dtype, device=activationSparse.device).coalesce()
			if(useSANI):
				if(algorithmMatrixSANImethod=="enforceActivationAcrossSegments"):
					if(enforceActivationAcrossSegmentsIgnoreInternalColumn):
						lastSegmentConstraint = segmentDistances.adjacentColumnSegment
					else:
						lastSegmentConstraint = arrayIndexSegmentLast
					if(lastSegmentConstraint < arrayIndexSegmentFirst or lastSegmentConstraint >= arrayNumberOfSegments):
						raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: lastSegmentConstraint out of range")
					if(algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
						featureNeuronsActive = GIAANNcmn_sparseTensors.selectAindicesContainedInBBinaryTree(featureNeuronsActive, segmentActivations[lastSegmentConstraint])
					elif(algorithmMatrixSANIenforceRequirement=="enforceAllSegmentsMustBeActive"):
						for segmentIndex in GIAANNcmn_sparseTensors.calculateAllSegmentConstraintIndexRange(lastSegmentConstraint):
							featureNeuronsActive = GIAANNcmn_sparseTensors.selectAindicesContainedInBBinaryTree(featureNeuronsActive, segmentActivations[segmentIndex])
					elif(algorithmMatrixSANIenforceRequirement!="enforceAnySegmentMustBeActive"):
						raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: algorithmMatrixSANIenforceRequirement is invalid")
				elif(algorithmMatrixSANImethod!="doNotEnforceActivationAcrossSegments"):
					raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: algorithmMatrixSANImethod is invalid")
			else:
				featureNeuronsActive = segmentActivations[arrayIndexSegmentLast]
			if(featureNeuronsActive._nnz() == arrayIndexSegmentFirst):
				result = pt.zeros((), dtype=activationValues.dtype, device=activationValues.device)
			else:
				result = featureNeuronsActive.values().max()
			if(inferenceSourceActivationsBoolean):
				result = (result > arrayIndexSegmentFirst).to(result.dtype)
	else:
		raise RuntimeError("calculateFeatureNeuronSourceActivationPredictBinaryTree error: requires multipleDendriticBranchesBinaryTree")
	return result

def calculateFeatureNeuronSourceActivationPredictNonBinary(globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex):
	featureNeuronsActive = GIAANNcmn_sparseTensors.neuronActivationSparse(globalFeatureNeuronsActivation, algorithmMatrixSANImethod)
	
	sourceColumnIndex = int(sourceColumnIndex)
	sourceFeatureIndex = int(sourceFeatureIndex)
	if(featureNeuronsActive.is_sparse):
		featureNeuronsActive = featureNeuronsActive.coalesce()
		if(featureNeuronsActive.dim() == 3):
			branchCount = featureNeuronsActive.size(0)
			indices = featureNeuronsActive.indices()
			values = featureNeuronsActive.values()
			mask = (indices[1] == sourceColumnIndex) & (indices[2] == sourceFeatureIndex)
			featureNeuronsActiveDense = pt.zeros((branchCount,), dtype=values.dtype, device=values.device)
			if(mask.any()):
				branchIndices = indices[0, mask]
				featureNeuronsActiveDense.index_add_(0, branchIndices, values[mask])
			featureNeuronsActive = featureNeuronsActiveDense
		elif(featureNeuronsActive.dim() == 2):
			indices = featureNeuronsActive.indices()
			values = featureNeuronsActive.values()
			mask = (indices[0] == sourceColumnIndex) & (indices[1] == sourceFeatureIndex)
			if(mask.any()):
				featureNeuronsActive = values[mask].sum()
			else:
				featureNeuronsActive = pt.zeros((), dtype=values.dtype, device=values.device)
		else:
			featureNeuronsActive = featureNeuronsActive.to_dense()
			if(featureNeuronsActive.dim() == 3):
				featureNeuronsActive = featureNeuronsActive[:, sourceColumnIndex, sourceFeatureIndex]
			else:
				featureNeuronsActive = featureNeuronsActive[sourceColumnIndex, sourceFeatureIndex]
	else:
		if(featureNeuronsActive.dim() == 3):
			featureNeuronsActive = featureNeuronsActive[:, sourceColumnIndex, sourceFeatureIndex]
		else:
			featureNeuronsActive = featureNeuronsActive[sourceColumnIndex, sourceFeatureIndex]
	if(patchMultipleDendriticBranchesSourceActivationBoolean):
		# Collapse branch outputs before Booleanisation so one fired neuron always emits a source activation of one.
		if(multipleDendriticBranches and featureNeuronsActive.dim() == 1):
			featureNeuronsActive = featureNeuronsActive.sum()
		if(inferenceSourceActivationsBoolean):
			featureNeuronsActive = (featureNeuronsActive > 0).to(featureNeuronsActive.dtype)	#ensure the source activation signal is binary (even with useSANI)
	else:
		if(inferenceSourceActivationsBoolean):
			featureNeuronsActive = (featureNeuronsActive > 0).to(featureNeuronsActive.dtype)	#ensure the source activation signal is binary (even with useSANI)
		if(multipleDendriticBranches and featureNeuronsActive.dim() == 1):
			featureNeuronsActive = featureNeuronsActive.sum()
	result = featureNeuronsActive
	return result

def transformFeatureNeuronsTargetActivationPredict(featureNeuronsTargetActivation):
	if(inferenceActivationFunction):
		result = activationFunction(featureNeuronsTargetActivation)
		#print("featureNeuronsTargetActivation = ", featureNeuronsTargetActivation)
	else:
		result = featureNeuronsTargetActivation*j1
	if(inferenceFeatureSegmentWeighting):
		result = weightInferenceFeatureSegmentInputs(result)
	return result

def weightInferenceFeatureSegmentInputs(activation):
	if(inferenceFeatureSegmentWeighting):
		if(not isinstance(activation, pt.Tensor) or not activation.is_sparse or not activation.is_floating_point() or activation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activation.sparse_dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activation.size(inferenceLeakyIntegrateAndFireSegmentDimension) != arrayNumberOfSegments):
			raise RuntimeError(inferenceFeatureSegmentWeightInvalidActivation)
		activation = activation.coalesce()
		indices = activation.indices()
		values = activation.values().clone()
		if(not pt.isfinite(values).all() or (values < inferenceFeatureSegmentWeightZero).any()):
			raise RuntimeError(inferenceFeatureSegmentWeightInvalidActivation)
		# Immediate feature evidence targets the artificial soma; weight it with the other feature-distance inputs.
		featureMask = indices[inferenceLeakyIntegrateAndFireSegmentDimension] >= arrayNumberOfSegmentsColumnType
		values[featureMask] *= inferenceFeatureSegmentWeight
		if(not pt.isfinite(values).all()):
			raise RuntimeError(inferenceFeatureSegmentWeightInvalidActivation)
		result = pt.sparse_coo_tensor(indices, values, size=activation.size(), dtype=activation.dtype, device=activation.device, is_coalesced=True)
	else:
		raise RuntimeError(inferenceFeatureSegmentWeightInvalidConfiguration)
	return result

def applyFeatureNeuronsTargetActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureNeuronsTargetActivation, globalFeatureNeuronsTime=None, sequenceWordIndex=None, sequenceColumnIndex=None, applySegmentActivations=True):
	if(debugInferenceMaxSegmentsPropagation):
		# Precomputed target activations, including auxiliary inputs, also pass this boundary.
		featureNeuronsTargetActivation = limitInferenceSegmentInputs(featureNeuronsTargetActivation)
	featureNeuronsTargetActivationApplied = featureNeuronsTargetActivation
	if(inferenceLeakyIntegrateAndFire):
		if(globalFeatureNeuronsActivation is None or featureNeuronsTargetActivation is None):
			raise RuntimeError("applyFeatureNeuronsTargetActivationPredict error: leaky integrate-and-fire activation tensors must not be None")
		if(not globalFeatureNeuronsActivation.is_sparse or not featureNeuronsTargetActivation.is_sparse):
			raise RuntimeError("applyFeatureNeuronsTargetActivationPredict error: leaky integrate-and-fire activation tensors must be sparse")
		if(globalFeatureNeuronsActivation.size() != featureNeuronsTargetActivation.size()):
			raise RuntimeError("applyFeatureNeuronsTargetActivationPredict error: leaky integrate-and-fire activation tensor shapes must match")
		if(useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver):
			globalFeatureNeuronsActivation = sparseDriver.addTensors(globalFeatureNeuronsActivation, featureNeuronsTargetActivation)
		else:
			globalFeatureNeuronsActivation = (globalFeatureNeuronsActivation.coalesce() + featureNeuronsTargetActivation.coalesce()).coalesce()
	else:
		if(inferenceUseNeuronFeaturePropertiesTimeExact):
			# spec step (a): only allow segment activation when the time difference to the previous segment is exactly 1.
			featureNeuronsTargetActivation = applyExactTimeActivationConstraint(featureNeuronsTargetActivation, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex)
			featureNeuronsTargetActivationApplied = featureNeuronsTargetActivation

		#update the activations of the target nodes;
		if(useSANI):
			if(algorithmMatrixSANImethod=="enforceActivationAcrossSegments"):
				if(enforceSequentialActivation):
					if(inferenceApplySequentialActivationSparse):
						globalFeatureNeuronsActivation, featureNeuronsTargetActivationApplied = applySequentialActivationSparse(globalFeatureNeuronsActivation, featureNeuronsTargetActivation)
					else:
						globalFeatureNeuronsActivation, featureNeuronsTargetActivationApplied = applySequentialActivationDense(globalFeatureNeuronsActivation, featureNeuronsTargetActivation)
				else:
					globalFeatureNeuronsActivation += featureNeuronsTargetActivation
			elif(algorithmMatrixSANImethod=="doNotEnforceActivationAcrossSegments"):
				globalFeatureNeuronsActivation += featureNeuronsTargetActivation
		else:
			globalFeatureNeuronsActivation += featureNeuronsTargetActivation
		applySegmentActivationsBooleanCurrent = inferenceSegmentActivationsBoolean and applySegmentActivations
		if(inferenceDuringTrainAdjustSynapseStrengthBiasTimingCalculations):
			applySegmentActivationsBooleanCurrent = False
		if(applySegmentActivationsBooleanCurrent):
			globalFeatureNeuronsActivation = applySegmentActivationsBoolean(globalFeatureNeuronsActivation)
		if(inferenceUseNeuronFeaturePropertiesTime):
			# spec step (a): store last timeValue for activated segments during each prediction step
			globalFeatureNeuronsTime = updateTimeValuesFromActivation(globalFeatureNeuronsTime, featureNeuronsTargetActivationApplied, sequenceWordIndex, sequenceColumnIndex)
	result = globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime
	return result

def limitInferenceSegmentInputs(activation):
	# Both enabled ranges are suffixes. Subsequent LIF advances can only move towards their enabled terminals.
	if(debugInferenceMaxSegmentsPropagation):
		if(not isinstance(activation, pt.Tensor) or not activation.is_sparse or activation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activation.sparse_dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or activation.size(inferenceLeakyIntegrateAndFireSegmentDimension) != arrayNumberOfSegments):
			raise ValueError(inferenceMaxSegmentsPropagationInvalidTensor)
		if(inferenceFirstEnabledFeatureSegment > arrayNumberOfSegmentsColumnType or inferenceFirstEnabledColumnSegment > arrayIndexSegmentFirst):
			activation = activation.coalesce()
			indices = activation.indices()
			segments = indices[inferenceLeakyIntegrateAndFireSegmentDimension]
			enabled = ((segments >= inferenceFirstEnabledColumnSegment) & (segments < arrayNumberOfSegmentsColumnType)) | (segments >= inferenceFirstEnabledFeatureSegment)
			if(not enabled.all().item()):
				activation = pt.sparse_coo_tensor(indices[:, enabled], activation.values()[enabled], size=activation.size(), is_coalesced=True)
	return activation

def processFeatureNeuronsTargetActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureNeuronsTargetActivation, globalFeatureNeuronsTime=None, sequenceWordIndex=None, sequenceColumnIndex=None):
	featureNeuronsTargetActivation = transformFeatureNeuronsTargetActivationPredict(featureNeuronsTargetActivation)
	result = applyFeatureNeuronsTargetActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureNeuronsTargetActivation, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex)
	return result

def processFeaturesActivePredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureConnections, sourceColumnIndex, sourceFeatureIndex, globalFeatureNeuronsTime=None, sequenceWordIndex=None, sequenceColumnIndex=None, sourceActivationMultiplier=None, reviewSourceActivationState=None):
	if(inferenceReviewPatch2PreserveSelfTransitions and reviewSourceActivationState is not None):
		featureNeuronsActive = calculateFeatureNeuronSourceActivationPredict(databaseNetworkObject, reviewSourceActivationState, sourceColumnIndex, sourceFeatureIndex)
	else:
		featureNeuronsActive = calculateFeatureNeuronSourceActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex)

	#target neuron activation dependence on connection strength;
	if(useGPUCPUhybridCustomSparseTensorDriver):
		featureConnectionsStrengthStored = sparseDriver.selectLeading(featureConnections, databaseNetworkObject.arrayIndexPropertiesStrengthIndex)
	else:
		featureConnectionsStrengthStored = featureConnections[databaseNetworkObject.arrayIndexPropertiesStrengthIndex]
	featureConnectionsStrength = featureConnectionsStrengthStored
	if(inferenceConnectionStrengthPOSdependence):
		featureConnectionsPos = featureConnections[databaseNetworkObject.arrayIndexPropertiesPosIndex]
	if(inferenceConnectionStrengthPOSdependence):
		featureConnectionsStrength = applyConnectionStrengthPOSdependenceInference(databaseNetworkObject, featureConnectionsStrength, featureConnectionsPos, sourceColumnIndex)
	featureConnectionsStrengthRaw = featureConnectionsStrength
	if(inferenceConnectionsStrengthBoolean):
		featureConnectionsStrength = featureConnectionsStrength.bool().float()
	
	if(featureNeuronsActive.dim() > 0):
		featureNeuronsActive = featureNeuronsActive.reshape(-1)
	featureNeuronsTargetActivation = calculateFeatureNeuronsTargetActivationPredict(featureConnectionsStrength, featureNeuronsActive)
	if(inferenceDuringTrainAdjustSynapseStrengthBiasTimingCalculations):
		if(inferenceConnectionsStrengthBoolean):
			featureNeuronsTargetActivation = calculateFeatureNeuronsTargetActivationPredict(featureConnectionsStrengthRaw, featureNeuronsActive)

	if(sourceActivationMultiplier is not None):
		sourceActivationMultiplier = float(sourceActivationMultiplier)
		if(sourceActivationMultiplier < auxiliaryNeuronsSimilarWordsMinimumSimilarity or sourceActivationMultiplier > auxiliaryNeuronsSimilarWordsMaximumSimilarity):
			raise RuntimeError("processFeaturesActivePredict error: sourceActivationMultiplier out of range")
		featureNeuronsTargetActivation = featureNeuronsTargetActivation * sourceActivationMultiplier
	if(inferenceDuringTrainAdjustSynapseStrength):
		if(inferenceDuringTrainAdjustSynapseStrengthDecrementInference):
			GIAANNcmn_inferenceDuringTrain.updateInferenceDuringTrainConnectionsActive(databaseNetworkObject, featureNeuronsTargetActivation, featureConnectionsStrengthStored, sourceColumnIndex, sourceFeatureIndex)
	result = processFeatureNeuronsTargetActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureNeuronsTargetActivation, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex)
	return result

def processFeaturesActivePredictEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureConnections, sourceColumnIndex, sourceFeatureIndex, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime=None, sequenceWordIndex=None, sequenceColumnIndex=None, sourceActivationMultiplier=None, reviewSourceActivationState=None):
	result = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		if(inferenceReviewPatch2PreserveSelfTransitions and reviewSourceActivationState is not None):
			featureNeuronsActive = calculateFeatureNeuronSourceActivationPredict(databaseNetworkObject, reviewSourceActivationState, sourceColumnIndex, sourceFeatureIndex)
		else:
			featureNeuronsActive = calculateFeatureNeuronSourceActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, sourceColumnIndex, sourceFeatureIndex)
		if(useGPUCPUhybridCustomSparseTensorDriver):
			featureConnectionsStrengthStored = sparseDriver.selectLeading(featureConnections, databaseNetworkObject.arrayIndexPropertiesStrengthIndex)
		else:
			featureConnectionsStrengthStored = featureConnections[databaseNetworkObject.arrayIndexPropertiesStrengthIndex]
		if(trainDendriticBranchesPredictionErrorCorrection):
			if(executionMode == dendriticCorrectionTrainMode):
				GIAANNcmn_dendriticPredictionErrorCorrection.recordSource(databaseNetworkObject, featureConnectionsStrengthStored, sourceColumnIndex, sourceFeatureIndex, sequenceWordIndex, featureNeuronsActive)
		if(inferenceContextLikelihood):
			GIAANNcmn_predictionContextLikelihood.recordContextLikelihoodSource(databaseNetworkObject, featureConnectionsStrengthStored, sequenceWordIndex)
		featureConnectionsStrength = featureConnectionsStrengthStored
		if(inferenceConnectionStrengthPOSdependence):
			featureConnectionsPos = featureConnections[databaseNetworkObject.arrayIndexPropertiesPosIndex]
			featureConnectionsStrength = applyConnectionStrengthPOSdependenceInference(databaseNetworkObject, featureConnectionsStrength, featureConnectionsPos, sourceColumnIndex)
		featureConnectionsStrengthRaw = featureConnectionsStrength
		if(inferenceConnectionsStrengthBoolean):
			featureConnectionsStrength = featureConnectionsStrength.bool().float()
		if(featureNeuronsActive.dim() > 0):
			featureNeuronsActive = featureNeuronsActive.reshape(-1)
		featureNeuronsTargetActivation = calculateFeatureNeuronsTargetActivationPredict(featureConnectionsStrength, featureNeuronsActive)
		if(inferenceDuringTrainAdjustSynapseStrengthBiasTimingCalculations and inferenceConnectionsStrengthBoolean):
			featureNeuronsTargetActivation = calculateFeatureNeuronsTargetActivationPredict(featureConnectionsStrengthRaw, featureNeuronsActive)
		if(sourceActivationMultiplier is not None):
			sourceActivationMultiplier = float(sourceActivationMultiplier)
			if(sourceActivationMultiplier < auxiliaryNeuronsSimilarWordsMinimumSimilarity or sourceActivationMultiplier > auxiliaryNeuronsSimilarWordsMaximumSimilarity):
				raise RuntimeError("processFeaturesActivePredictEnforceLastSegment error: sourceActivationMultiplier out of range")
			featureNeuronsTargetActivation = featureNeuronsTargetActivation * sourceActivationMultiplier
		if(inferenceDuringTrainAdjustSynapseStrength and inferenceDuringTrainAdjustSynapseStrengthDecrementInference):
			GIAANNcmn_inferenceDuringTrain.updateInferenceDuringTrainConnectionsActive(databaseNetworkObject, featureNeuronsTargetActivation, featureConnectionsStrengthStored, sourceColumnIndex, sourceFeatureIndex)
		featureNeuronsTargetActivation = transformFeatureNeuronsTargetActivationPredict(featureNeuronsTargetActivation)
		featureNeuronsTargetActivation, somaActivationFromLastSegmentKeys = mergeLeakyIntegrateAndFireCurrentSomaActivationKeys(somaActivationFromLastSegmentKeys, featureNeuronsTargetActivation)
		globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime = applyFeatureNeuronsTargetActivationPredict(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, featureNeuronsTargetActivation, globalFeatureNeuronsTime, sequenceWordIndex, sequenceColumnIndex)
		result = globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, somaActivationFromLastSegmentKeys
	else:
		raise RuntimeError("processFeaturesActivePredictEnforceLastSegment error: requires inferenceLeakyIntegrateAndFire enforceLastSegmentMustBeActive")
	return result

def mergeLeakyIntegrateAndFireCurrentSomaActivationKeys(somaActivationFromLastSegmentKeys, featureNeuronsTargetActivation):
	result = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		if(somaActivationFromLastSegmentKeys is None or somaActivationFromLastSegmentKeys.dim() != 1 or somaActivationFromLastSegmentKeys.dtype != pt.long):
			raise RuntimeError("mergeLeakyIntegrateAndFireCurrentSomaActivationKeys error: somaActivationFromLastSegmentKeys is invalid")
		if(featureNeuronsTargetActivation is None or not featureNeuronsTargetActivation.is_sparse):
			raise RuntimeError("mergeLeakyIntegrateAndFireCurrentSomaActivationKeys error: featureNeuronsTargetActivation must be sparse")
		if(featureNeuronsTargetActivation.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or featureNeuronsTargetActivation.shape[inferenceLeakyIntegrateAndFireBranchDimension] != multipleDendriticBranchesNumber or featureNeuronsTargetActivation.shape[inferenceLeakyIntegrateAndFireSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError("mergeLeakyIntegrateAndFireCurrentSomaActivationKeys error: featureNeuronsTargetActivation shape is invalid")
		if(somaActivationFromLastSegmentKeys.device != featureNeuronsTargetActivation.device):
			raise RuntimeError("mergeLeakyIntegrateAndFireCurrentSomaActivationKeys error: activation tensors must use the same device")
		activationSparse = featureNeuronsTargetActivation.coalesce()
		activationIndices = activationSparse.indices()
		activationValues = activationSparse.values()
		# Incoming feature connections in the nearest distance group activate the soma directly.
		somaActivationMask = (activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentSoma) & (activationValues > 0)
		if(useSANIcolumns):
			# Column-only LIF keeps the terminal column signal transient in the last column segment rather than storing it in the soma.
			somaActivationMask = somaActivationMask | ((activationIndices[inferenceLeakyIntegrateAndFireSegmentDimension] == arrayIndexSegmentLastColumn) & (activationValues > 0))
		maxConcepts = activationSparse.shape[inferenceLeakyIntegrateAndFireConceptDimension]
		maxFeatures = activationSparse.shape[inferenceLeakyIntegrateAndFireFeatureDimension]
		currentSomaActivationKeys = calculateLeakyIntegrateAndFireBranchColumnFeatureKeys(activationIndices[inferenceLeakyIntegrateAndFireBranchDimension, somaActivationMask].long(), activationIndices[inferenceLeakyIntegrateAndFireConceptDimension, somaActivationMask].long(), activationIndices[inferenceLeakyIntegrateAndFireFeatureDimension, somaActivationMask].long(), int(maxConcepts), int(maxFeatures))
		if(somaActivationFromLastSegmentKeys.numel() > 0 and currentSomaActivationKeys.numel() > 0):
			resultKeys = pt.cat((somaActivationFromLastSegmentKeys, currentSomaActivationKeys))
		elif(somaActivationFromLastSegmentKeys.numel() > 0):
			resultKeys = somaActivationFromLastSegmentKeys
		else:
			resultKeys = currentSomaActivationKeys
		if(resultKeys.numel() > 0):
			resultKeys = pt.unique(resultKeys, sorted=True)
		result = activationSparse, resultKeys
	else:
		raise RuntimeError("mergeLeakyIntegrateAndFireCurrentSomaActivationKeys error: requires inferenceLeakyIntegrateAndFire enforceLastSegmentMustBeActive")
	return result

def calculateFeatureNeuronsTargetActivationPredict(featureConnectionsStrength, featureNeuronsActive):
	result = None
	if(debugInferenceMaxSegmentsPropagation):
		featureConnectionsStrength = limitInferenceSegmentInputs(featureConnectionsStrength)
	if((useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver) and inferenceReviewPatch14NormaliseConnectionInputs and isinstance(featureConnectionsStrength, pt.Tensor) and featureConnectionsStrength.dim() == inferenceLeakyIntegrateAndFireNeuronTensorRank and featureNeuronsActive.dtype == pt.float32 and (featureNeuronsActive.device.type == gpuCustomSparseTensorDriverCPU or (useGPUcustomSparseTensorDriver and featureNeuronsActive.device == featureConnectionsStrength.device)) and not featureNeuronsActive.requires_grad and featureNeuronsActive.shape in ((), (1,)) and sparseDriver.canNormalise(featureConnectionsStrength)):
		result = sparseDriver.normalise(featureConnectionsStrength, featureNeuronsActive.item())
	else:
		if(inferenceReviewPatch14NormaliseConnectionInputs):
			featureConnectionsStrength = normaliseReviewSourceConnectionInputs(featureConnectionsStrength)
		if(featureConnectionsStrength.is_sparse):
			if(featureNeuronsActive.dim() == 0):
				branchCount = featureConnectionsStrength.size(0)
				branchValues = pt.full((branchCount,), featureNeuronsActive.item(), dtype=featureNeuronsActive.dtype, device=featureNeuronsActive.device)
				result = GIAANNcmn_sparseTensors.scaleSparseTensorByBranchValues(featureConnectionsStrength, branchValues)
			else:
				result = GIAANNcmn_sparseTensors.scaleSparseTensorByBranchValues(featureConnectionsStrength, featureNeuronsActive)
		else:
			if(featureNeuronsActive.dim() == 0):
				result = featureConnectionsStrength * featureNeuronsActive
			else:
				result = featureConnectionsStrength * featureNeuronsActive.view(-1, 1, 1, 1)
	return result

def normaliseReviewSourceConnectionInputs(featureConnectionsStrength):
	if(inferenceReviewPatch14NormaliseConnectionInputs):
		if(not isinstance(featureConnectionsStrength, pt.Tensor) or not featureConnectionsStrength.is_sparse or not featureConnectionsStrength.is_floating_point()):
			raise RuntimeError(inferenceReviewPatch14InvalidConnections)
		if(featureConnectionsStrength.dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or featureConnectionsStrength.sparse_dim() != inferenceLeakyIntegrateAndFireNeuronTensorRank or featureConnectionsStrength.size(inferenceLeakyIntegrateAndFireBranchDimension) != multipleDendriticBranchesNumber or featureConnectionsStrength.size(inferenceLeakyIntegrateAndFireSegmentDimension) != arrayNumberOfSegments or min(featureConnectionsStrength.size()) <= inferenceReviewPatch14MinimumStrength):
			raise RuntimeError(inferenceReviewPatch14InvalidConnections)
		if((useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver) and sparseDriver.canNormalise(featureConnectionsStrength)):
			result = sparseDriver.normalise(featureConnectionsStrength)
		else:
			connectionIndices = featureConnectionsStrength._indices()
			connectionShape = pt.tensor(featureConnectionsStrength.size(), dtype=connectionIndices.dtype, device=connectionIndices.device).unsqueeze(inferenceReviewPatch14EntryDimension)
			if((connectionIndices < inferenceReviewPatch14MinimumStrength).any() or (connectionIndices >= connectionShape).any() or not pt.isfinite(featureConnectionsStrength._values()).all() or (featureConnectionsStrength._values() < inferenceReviewPatch14MinimumStrength).any()):
				raise RuntimeError(inferenceReviewPatch14InvalidConnections)
			connectionsSparse = featureConnectionsStrength.coalesce()
			connectionIndices = connectionsSparse.indices()
			connectionValues = connectionsSparse.values().clone()
			if(not pt.isfinite(connectionValues).all()):
				raise RuntimeError(inferenceReviewPatch14InvalidConnections)
			# This tensor belongs to one exact source neuron; only its outgoing targets share a segment maximum.
			segmentIndices = connectionIndices[inferenceLeakyIntegrateAndFireSegmentDimension]
			segmentMaxima = pt.zeros((arrayNumberOfSegments,), dtype=connectionValues.dtype, device=connectionValues.device)
			segmentMaxima.scatter_reduce_(inferenceReviewPatch14VectorDimension, segmentIndices, connectionValues, reduce=inferenceReviewPatch14MaximumReduction)
			positiveConnections = connectionValues > inferenceReviewPatch14MinimumStrength
			# Empty and zero-only segments emit no input; never divide their weights by zero.
			if(inferenceSynapticResponsePower):
				if(inferenceSynapticResponseExponent == inferenceSynapticResponseMaximumExponent):
					# Preserve the original floating-point arithmetic for the identity response.
					connectionValues[positiveConnections] *= inferenceReviewPatch14ReferenceStrength / segmentMaxima[segmentIndices[positiveConnections]]
				else:
					connectionValues[positiveConnections] = inferenceReviewPatch14ReferenceStrength*(connectionValues[positiveConnections]/segmentMaxima[segmentIndices[positiveConnections]]).pow(inferenceSynapticResponseExponent)
			else:
				connectionValues[positiveConnections] *= inferenceReviewPatch14ReferenceStrength / segmentMaxima[segmentIndices[positiveConnections]]
			if(useSANIcolumns or useSANIfeaturesAndColumns):
				columnConnections = segmentIndices <= arrayIndexSegmentLastColumn
				connectionValues[columnConnections] *= inferenceReviewPatch14ColumnInputGain
			if(not pt.isfinite(connectionValues).all() or (connectionValues[positiveConnections] <= inferenceReviewPatch14MinimumStrength).any()):
				raise RuntimeError(inferenceReviewPatch14InvalidNormalisedStrength)
			# Preserve the stored weights and coordinates; source activation and the existing sigmoid follow this transformation.
			result = pt.sparse_coo_tensor(connectionIndices, connectionValues, size=connectionsSparse.size(), dtype=connectionsSparse.dtype, device=connectionsSparse.device).coalesce()
	else:
		raise RuntimeError(inferenceReviewPatch14InvalidConfiguration)
	return result

def selectActivatedBranchIndex(globalFeatureNeuronsActivation, columnIndex, featureIndex):
	result = arrayIndexSegmentFirst
	if(useTargetRoutedBranches):
		import GIAANNcmn_targetRoutedBranches
		result = GIAANNcmn_targetRoutedBranches.selectBranch(globalFeatureNeuronsActivation, columnIndex, featureIndex)
	elif(inferenceLeakyIntegrateAndFire):
		result = inferenceLeakyIntegrateAndFireSomaBranchIndex
	elif(multipleDendriticBranchesBinaryTree):
		result = selectActivatedBinaryTreeRootBranchIndex(globalFeatureNeuronsActivation, columnIndex, featureIndex)
	elif(not multipleDendriticBranches):
		result = arrayIndexSegmentFirst
	elif(globalFeatureNeuronsActivation is None):
		result = arrayIndexSegmentFirst
	elif(globalFeatureNeuronsActivation.is_sparse):
		if(globalFeatureNeuronsActivation._nnz() != arrayIndexSegmentFirst):
			indices = globalFeatureNeuronsActivation._indices()
			values = globalFeatureNeuronsActivation._values()
			mask = (indices[2] == columnIndex) & (indices[3] == featureIndex)
			if(pt.any(mask)):
				selectedActivation = pt.sparse_coo_tensor(indices[:2, mask], values[mask], size=globalFeatureNeuronsActivation.size()[:2], dtype=values.dtype, device=values.device).coalesce()
				branchIndices = selectedActivation.indices()[0]
				uniqueBranchIndices, inverseBranchIndices = pt.unique(branchIndices, sorted=True, return_inverse=True)
				branchScores = pt.zeros((uniqueBranchIndices.shape[0],), dtype=values.dtype, device=values.device)
				branchScores.index_add_(arrayIndexSegmentFirst, inverseBranchIndices, selectedActivation.values())
				result = int(uniqueBranchIndices[pt.argmax(branchScores)].item())
	else:
		activationSlice = globalFeatureNeuronsActivation[:, :, columnIndex, featureIndex]
		if(activationSlice.numel() != arrayIndexSegmentFirst):
			branchScores = activationSlice.sum(dim=1)
			result = int(pt.argmax(branchScores).item())
	return result

def selectActivatedBinaryTreeRootBranchIndex(globalFeatureNeuronsActivation, columnIndex, featureIndex):
	result = arrayIndexSegmentFirst
	if(multipleDendriticBranchesBinaryTree):
		if(globalFeatureNeuronsActivation is None):
			result = arrayIndexSegmentFirst
		else:
			featureNeuronsActive = GIAANNcmn_sparseTensors.neuronActivationSparse(globalFeatureNeuronsActivation, algorithmMatrixSANImethod)
			if(featureNeuronsActive.is_sparse):
				featureNeuronsActive = featureNeuronsActive.coalesce()
				featureIndices = featureNeuronsActive.indices()
				featureValues = featureNeuronsActive.values()
				featureMask = (featureIndices[1] == columnIndex) & (featureIndices[2] == featureIndex)
				branchScores = pt.zeros((multipleDendriticBranchesNumber,), dtype=featureValues.dtype, device=featureValues.device)
				if(featureMask.any()):
					branchScores.index_add_(arrayIndexSegmentFirst, featureIndices[0, featureMask], featureValues[featureMask])
					result = int(pt.argmax(branchScores).item())
			else:
				if(featureNeuronsActive.dim() != 3):
					raise RuntimeError("selectActivatedBinaryTreeRootBranchIndex error: feature activation rank is invalid")
				if(columnIndex < arrayIndexSegmentFirst or columnIndex >= featureNeuronsActive.shape[1] or featureIndex < arrayIndexSegmentFirst or featureIndex >= featureNeuronsActive.shape[2]):
					raise RuntimeError("selectActivatedBinaryTreeRootBranchIndex error: target neuron index out of range")
				result = int(pt.argmax(featureNeuronsActive[:, columnIndex, featureIndex]).item())
	else:
		raise RuntimeError("selectActivatedBinaryTreeRootBranchIndex error: requires multipleDendriticBranchesBinaryTree")
	return result

def applyConnectionStrengthPOSdependenceInference(databaseNetworkObject, featureConnectionsStrength, featureConnectionsPos, sourceConceptIndex):
	posLookup = getConnectionStrengthPOSdependenceLookup(databaseNetworkObject)
	if posLookup:
		featureConnectionsStrength = featureConnectionsStrength.coalesce()
		if featureConnectionsStrength._nnz() == 0:
			printe("featureConnectionsStrength._nnz() == 0")
			#return featureConnectionsStrength
		if featureConnectionsPos is None:
			printe("featureConnectionsPos is None")
			#return featureConnectionsStrength
		featureConnectionsPos = featureConnectionsPos.coalesce()
		if featureConnectionsPos._nnz() == 0:
			printe("featureConnectionsPos._nnz() == 0")
			#return featureConnectionsStrength
		strengthIndices = featureConnectionsStrength.indices()
		strengthValues = featureConnectionsStrength.values()
		posIndices = featureConnectionsPos.indices()
		posValues = featureConnectionsPos.values()
		if strengthIndices.shape[1] == posIndices.shape[1] and pt.equal(strengthIndices, posIndices):
			alignedPosValues = posValues
		else:
			posIndicesCPU = posIndices.cpu()
			posValuesCPU = posValues.cpu()
			posIndexMap = {tuple(posIndicesCPU[:, idx].tolist()): posValuesCPU[idx].item() for idx in range(posIndicesCPU.shape[1])}
			strengthIndicesCPU = strengthIndices.cpu()
			alignedPosList = []
			for idx in range(strengthIndicesCPU.shape[1]):
				key = tuple(strengthIndicesCPU[:, idx].tolist())
				alignedPosList.append(posIndexMap.get(key, 0.0))
			alignedPosValues = pt.tensor(alignedPosList, dtype=posValues.dtype, device=posValues.device)
		alignedPosValues = alignedPosValues.long()
		if(connectionStrengthPOSdependenceExternal and sourceConceptIndex is not None):
			scopeMask = (strengthIndices[2] != sourceConceptIndex)
		else:
			scopeMask = pt.ones(strengthIndices.shape[1], dtype=pt.bool, device=strengthValues.device)
		if not pt.any(scopeMask):
			return featureConnectionsStrength
		else:
			scaleTensor = pt.ones_like(strengthValues)
			for posIndex, scaleValue in posLookup:
				if scaleValue == 1:
					continue
				posMask = (alignedPosValues == posIndex) & scopeMask
				if pt.any(posMask):
					scaleTensor[posMask] = scaleValue
			strengthValues *= scaleTensor
	return featureConnectionsStrength

def activationFunction(x):
	'''
	A non-linear activation function similar to a sigmoid that outputs from 0 to +1, but the slope of the function goes to 0 at approx 50 instead of 5. 
	The function outputs 0 when the input is 0. All input will be positive. 
	'''
	if x.is_sparse:
		indices = x._indices()
		values = x._values()
		transformedValues = hybridActivation(values)
		z = pt.sparse_coo_tensor(indices, transformedValues, x.size(), device=x.device)
	else:
		z = hybridActivation(x)
	return z

def hybridActivation(x, scale=100.0):
	#print("x = ", x)
	f = (pt.sigmoid(x / scale) - 0.5 ) * 2.0
	#print("f = ", f)
	return f
