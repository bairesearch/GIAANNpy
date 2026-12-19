"""GIAANNcmn_prediction.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common prediction

"""

import torch as pt
import time
import math

from GIAANNcmn_globalDefs import *
import GIAANNcmn_segmentDistances as segmentDistances
if(inferenceUpgradeReadout):
	import GIAANNcmn_predictionUpgrades
if(inferenceUpgradePrefixOnlyEvaluation):
	import GIAANNnlp_observableAnchors
if(trainDendriticBranchesPredictionErrorCorrection):
	import GIAANNcmn_dendriticPredictionErrorCorrection
if(inferenceContextLikelihood):
	import GIAANNcmn_predictionContextLikelihood
if(inferenceColumnLikelihood):
	import GIAANNcmn_predictionColumnLikelihood
import GIAANNcmn_debug
import GIAANNcmn_count
import GIAANNcmn_databaseNetwork
import GIAANNcmn_databaseNetworkTrain
import GIAANNcmn_databaseNetworkDraw
import GIAANNcmn_sparseTensors
import GIAANNcmn_inferenceDuringTrain
import GIAANNnlp_sequenceTokens
import GIAANNcmn_predictionBeamSearch
import GIAANNnlp_sequenceConcepts
import GIAANNcmn_predictionActivate
import GIAANNcmn_predictionConstraints
if(optimiseInferenceSparseBurst):
	import GIAANNcmn_predictionSparse
if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures or inferencePoolObservedTokenOnAbstention):
	import GIAANNcmn_predictionPoolTransitions
if(inferenceInferMissingFeatures):
	import GIAANNcmn_predictionInferMissingFeatures
if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
	import GIAANNnlp_auxiliaryNeuronsSimilarWords
if(inferenceReportGroundedAccuracy):
	import GIAANNnlp_groundedEval

totalInferenceTop1Matches = 0
totalInferenceTop1Tokens = 0
totalInferenceTop1PredictionMatches = 0
totalInferenceTop1PredictionTokens = 0
totalInferenceTop1NegativeLogProbabilitySum = 0.0
totalInferenceTop1BitsPerByteTokens = 0
totalInferenceTop1BitsPerByteBytes = 0
totalInferenceTop1ProbabilitySumModified = 0.0

def resetInferenceTop1AccuracyCounts():
	global totalInferenceTop1Matches
	global totalInferenceTop1Tokens
	global totalInferenceTop1PredictionMatches
	global totalInferenceTop1PredictionTokens
	global totalInferenceTop1NegativeLogProbabilitySum
	global totalInferenceTop1BitsPerByteTokens
	global totalInferenceTop1BitsPerByteBytes
	global totalInferenceTop1ProbabilitySumModified
	totalInferenceTop1Matches = 0
	totalInferenceTop1Tokens = 0
	totalInferenceTop1PredictionMatches = 0
	totalInferenceTop1PredictionTokens = 0
	totalInferenceTop1NegativeLogProbabilitySum = 0.0
	totalInferenceTop1BitsPerByteTokens = 0
	totalInferenceTop1BitsPerByteBytes = 0
	totalInferenceTop1ProbabilitySumModified = 0.0
	return

def addInferenceTop1AccuracyCount(featurePredictionTargetMatch, seedPhase):
	if(printInferenceTop1Accuracy):
		if(featurePredictionTargetMatch):
			matchValue = 1
		else:
			matchValue = 0
		global totalInferenceTop1Matches
		global totalInferenceTop1Tokens
		global totalInferenceTop1PredictionMatches
		global totalInferenceTop1PredictionTokens
		totalInferenceTop1Matches += matchValue
		totalInferenceTop1Tokens += 1
		if(not seedPhase):
			totalInferenceTop1PredictionMatches += matchValue
			totalInferenceTop1PredictionTokens += 1
	return

def addInferenceTop1AccuracyBitsPerByteProbability(targetProbability):
	if(printInferenceTop1AccuracyBitsPerByte):
		if(targetProbability is None):
			raise RuntimeError("addInferenceTop1AccuracyBitsPerByteProbability error: targetProbability is None")
		if(targetProbability < 0.0 or targetProbability > 1.0):
			raise RuntimeError("addInferenceTop1AccuracyBitsPerByteProbability error: targetProbability must be within [0, 1]")
		global totalInferenceTop1NegativeLogProbabilitySum
		global totalInferenceTop1BitsPerByteTokens
		global totalInferenceTop1ProbabilitySumModified
		totalInferenceTop1BitsPerByteTokens += 1
		totalInferenceTop1ProbabilitySumModified += targetProbability
		if(targetProbability == 0.0):
			totalInferenceTop1NegativeLogProbabilitySum = math.inf
		elif(not math.isinf(totalInferenceTop1NegativeLogProbabilitySum)):
			totalInferenceTop1NegativeLogProbabilitySum += -math.log(targetProbability)
	return

def addInferenceTop1AccuracyBitsPerByteBytes(sequencePredict):
	if(printInferenceTop1AccuracyBitsPerByte):
		if(sequencePredict is None):
			raise RuntimeError("addInferenceTop1AccuracyBitsPerByteBytes error: sequencePredict is None")
		if(tokeniserSubword):
			sequenceBytes = GIAANNnlp_sequenceTokens.getTokeniserSubwordSequenceByteLength(sequencePredict)
		else:
			if(not hasattr(sequencePredict, "text")):
				raise RuntimeError("addInferenceTop1AccuracyBitsPerByteBytes error: sequencePredict has no text attribute")
			sequencePredictRaw = sequencePredict.text
			if(not isinstance(sequencePredictRaw, str)):
				raise RuntimeError("addInferenceTop1AccuracyBitsPerByteBytes error: sequencePredict text must be a str")
			sequenceBytes = len(sequencePredictRaw.encode(inferenceTop1AccuracyBitsPerByteTextEncoding))
		if(sequenceBytes <= 0):
			raise RuntimeError("addInferenceTop1AccuracyBitsPerByteBytes error: sequenceBytes must be > 0")
		global totalInferenceTop1BitsPerByteBytes
		totalInferenceTop1BitsPerByteBytes += sequenceBytes
	return

def printInferenceTop1Accuracy(databaseNetworkObject, autoresearchExecutionTimeInference=None, autoresearchExecutionTimeTrain=None):
	if(printInferenceTop1Accuracy):
		if(printInferenceTop1AccuracyBitsPerByte):
			if(totalInferenceTop1BitsPerByteTokens <= 0):
				if(printInferenceTop1AccuracyBitsPerByteModified):
					print("printInferenceTop1AccuracyBitsPerByteModified: no inference tokens recorded; skipping modified BPB")
				else:
					print("printInferenceTop1AccuracyBitsPerByte: no inference tokens recorded; skipping BPB")
			elif(totalInferenceTop1BitsPerByteBytes <= 0):
				if(printInferenceTop1AccuracyBitsPerByteModified):
					raise RuntimeError("printInferenceTop1AccuracyBitsPerByteModified error: totalInferenceTop1BitsPerByteBytes must be > 0")
				else:
					raise RuntimeError("printInferenceTop1AccuracyBitsPerByte error: totalInferenceTop1BitsPerByteBytes must be > 0")
			else:
				if(printInferenceTop1AccuracyBitsPerByteModified):
					averageProbabilityModified = totalInferenceTop1ProbabilitySumModified / totalInferenceTop1BitsPerByteTokens
					if(averageProbabilityModified < 0.0 or averageProbabilityModified > 1.0):
						raise RuntimeError("printInferenceTop1AccuracyBitsPerByteModified error: averageProbabilityModified must be within [0, 1]")
					if(averageProbabilityModified == 0.0):
						valLoss = math.inf
						bitsPerByte = math.inf
					else:
						valLoss = -math.log(averageProbabilityModified)
						bitsPerByte = (valLoss / math.log(2.0)) * (totalInferenceTop1BitsPerByteTokens / totalInferenceTop1BitsPerByteBytes)
				else:
					if(math.isinf(totalInferenceTop1NegativeLogProbabilitySum)):
						valLoss = math.inf
						bitsPerByte = math.inf
					else:
						valLoss = totalInferenceTop1NegativeLogProbabilitySum / totalInferenceTop1BitsPerByteTokens
						bitsPerByte = (valLoss / math.log(2.0)) * (totalInferenceTop1BitsPerByteTokens / totalInferenceTop1BitsPerByteBytes)
				if(useAutoresearch):
					if(printInferenceTop1AccuracyBitsPerByteModified):
						printInferenceTop1AccuracyAutoresearchSummary(databaseNetworkObject, "averageTop1BitsPerByteModified", bitsPerByte, autoresearchExecutionTimeInference, autoresearchExecutionTimeTrain)
					else:
						printInferenceTop1AccuracyAutoresearchSummary(databaseNetworkObject, "averageTop1BitsPerByte", bitsPerByte, autoresearchExecutionTimeInference, autoresearchExecutionTimeTrain)
				else:
					if(printInferenceTop1AccuracyBitsPerByteModified):
						print("averageTop1BitsPerByteModified: bitsPerByte = ", bitsPerByte, ", valLoss = ", valLoss, ", averageProbability = ", averageProbabilityModified, ", predictionTokens = ", totalInferenceTop1BitsPerByteTokens, ", inferenceBytes = ", totalInferenceTop1BitsPerByteBytes)
					else:
						print("averageTop1BitsPerByte: bitsPerByte = ", bitsPerByte, ", valLoss = ", valLoss, ", predictionTokens = ", totalInferenceTop1BitsPerByteTokens, ", inferenceBytes = ", totalInferenceTop1BitsPerByteBytes)
		elif(totalInferenceTop1Tokens <= 0 or totalInferenceTop1PredictionTokens <= 0):
			print("printInferenceTop1Accuracy: no prediction tokens recorded; skipping accuracy")
		else:
			predictionAccuracy = totalInferenceTop1PredictionMatches / totalInferenceTop1PredictionTokens
			inferenceAccuracy = totalInferenceTop1Matches / totalInferenceTop1Tokens
			if(useAutoresearch):
				printInferenceTop1AccuracyAutoresearchSummary(databaseNetworkObject, "averageTop1Accuracy", predictionAccuracy, autoresearchExecutionTimeInference, autoresearchExecutionTimeTrain)
			else:
				if(inferenceMeasureAccuracyConceptColumnSpecific or inferenceReportTokenAccuracyConstrainByColumn):
					print("averageTop1Accuracy (col): predictionTokens = ", predictionAccuracy, ", inferenceTokens = ", inferenceAccuracy)
				else:
					print("averageTop1Accuracy: predictionTokens = ", predictionAccuracy, ", inferenceTokens = ", inferenceAccuracy)
	return

def printInferenceTop1AccuracyAutoresearchSummary(databaseNetworkObject, metricName, metricValue, autoresearchExecutionTimeInference, autoresearchExecutionTimeTrain):
	if(databaseNetworkObject is None):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: databaseNetworkObject is None")
	if(metricName is None or metricName == ""):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: metricName must not be empty")
	if(metricValue is None):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: metricValue is None")
	if(autoresearchExecutionTimeInference is None):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: autoresearchExecutionTimeInference is None")
	if(autoresearchExecutionTimeTrain is None):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: autoresearchExecutionTimeTrain is None")
	if(autoresearchExecutionTimeInference < 0.0):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: autoresearchExecutionTimeInference must be >= 0")
	if(autoresearchExecutionTimeTrain < 0.0):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: autoresearchExecutionTimeTrain must be >= 0")
	totalExecutionTimeSeconds = autoresearchExecutionTimeTrain + autoresearchExecutionTimeInference
	if(totalExecutionTimeSeconds < 0.0):
		raise RuntimeError("printInferenceTop1AccuracyAutoresearchSummary error: totalExecutionTimeSeconds must be >= 0")
	peakVramBytes = max(GIAANNcmn_count.countGetGpuRamMaxAllocatedUsageBytes(), GIAANNcmn_count.countGetGpuRamMaxReservedUsageBytes())
	peakRamBytes = GIAANNcmn_count.countGetCpuRamMaxUsageBytes()
	peakVramMb = float(peakVramBytes) / (1024.0 * 1024.0)
	peakRamMb = float(peakRamBytes) / (1024.0 * 1024.0)
	print("---")
	print(metricName + ": ", metricValue)
	databaseMemoryGb = GIAANNcmn_count.calculateDatabaseSizeGiBFast()
	print("databaseMemoryGb: ", databaseMemoryGb)
	print("training_seconds: ", autoresearchExecutionTimeTrain)
	print("total_seconds: ", totalExecutionTimeSeconds)
	print("peak_vram_mb: ", peakVramMb)
	print("peak_ram_mb: ", peakRamMb)
	return

def addInferenceTop1AccuracyCountPadding(numSeedTokens, numPredictionTokens, seedTokensProcessed, predictionTokensProcessed):
	if(printInferenceTop1Accuracy):
		if(numSeedTokens is None or numPredictionTokens is None or seedTokensProcessed is None or predictionTokensProcessed is None):
			raise RuntimeError("addInferenceTop1AccuracyCountPadding error: token counts are None")
		if(numSeedTokens < 0 or numPredictionTokens < 0 or seedTokensProcessed < 0 or predictionTokensProcessed < 0):
			raise RuntimeError("addInferenceTop1AccuracyCountPadding error: token counts must be non-negative")
		remainingSeedTokens = int(numSeedTokens) - int(seedTokensProcessed)
		remainingPredictionTokens = int(numPredictionTokens) - int(predictionTokensProcessed)
		if(remainingSeedTokens < 0 or remainingPredictionTokens < 0):
			raise RuntimeError("addInferenceTop1AccuracyCountPadding error: processed token counts exceed expected token counts")
		for remainingSeedTokenIndex in range(remainingSeedTokens):
			addInferenceTop1AccuracyCount(False, True)
		for remainingPredictionTokenIndex in range(remainingPredictionTokens):
			addInferenceTop1AccuracyCount(False, False)
	return

def getInferenceTargetWord(tokensSequence, conceptMask, sequenceWordIndex):
	targetWord = None
	targetToken = tokensSequence[sequenceWordIndex]
	targetIsConceptFeature = bool(conceptMask[sequenceWordIndex].item())
	if(targetIsConceptFeature):
		if(tokeniserSubword and tokeniserSubwordColumnIdentificationByConsecutiveNounTokens):
			targetWord = GIAANNnlp_sequenceConcepts.getTokeniserSubwordConsecutiveNounTokensConceptName(tokensSequence, sequenceWordIndex)
		elif(tokeniserSubword and tokeniserSubwordColumnIdentificationByLemma):
			targetWord = GIAANNnlp_sequenceConcepts.getTokeniserSubwordLemmaConceptName(tokensSequence, sequenceWordIndex)
		else:
			if(targetToken.lemma is None):
				raise RuntimeError("getInferenceTargetWord error: concept token lemma is None")
			targetWord = targetToken.lemma
	else:
		targetWord = targetToken.word
	return targetWord

def getInferenceCandidateWord(databaseNetworkObject, columnIndex, featureIndex):
	candidateWord = None
	if(columnIndex < 0 or columnIndex >= len(databaseNetworkObject.conceptColumnsList)):
		raise RuntimeError("getInferenceCandidateWord error: columnIndex out of range")
	if(featureIndex == featureIndexPrimeConceptNeuron):
		candidateWord = databaseNetworkObject.conceptColumnsList[columnIndex]
	else:
		if(featureIndex < 0 or featureIndex >= len(databaseNetworkObject.conceptFeaturesList)):
			raise RuntimeError("getInferenceCandidateWord error: featureIndex out of range")
		candidateWord = databaseNetworkObject.conceptFeaturesList[featureIndex]
	return candidateWord

def calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys=None, selectedColumnIndex=None):
	targetProbability = 0.0
	sequenceColumnIndex = None
	if(globalFeatureNeuronsActivation is None):
		raise RuntimeError("calculateInferenceTargetProbability error: globalFeatureNeuronsActivation is None")
	if(inferenceUseNeuronFeaturePropertiesTime):
		if(globalFeatureNeuronsTime is None):
			raise RuntimeError("calculateInferenceTargetProbability error: globalFeatureNeuronsTime is None while inferenceUseNeuronFeaturePropertiesTime")
		if(useSANIcolumns or useSANIfeaturesAndColumns):
			sequenceColumnIndex = GIAANNcmn_predictionActivate.calculateSequenceColumnIndex(conceptMask, sequenceWordIndex)
	constraintState = GIAANNcmn_predictionConstraints.createConstraintState(allowedColumnsConstraint, constraintModePrediction)
	if(inferenceReviewPatch11ProspectiveColumnScoring):
		columnIndices, featureIndices, activationValues = GIAANNcmn_predictionBeamSearch.calculateSelectionActivationDistribution(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, constraintState, connectedColumnsConstraint, connectedColumnsFeatureMap, sequenceWordIndex, sequenceColumnIndex, True, somaActivationFromLastSegmentKeys, selectedColumnIndex=selectedColumnIndex)
	elif(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		columnIndices, featureIndices, activationValues = GIAANNcmn_predictionBeamSearch.calculateSelectionActivationDistribution(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, constraintState, connectedColumnsConstraint, connectedColumnsFeatureMap, sequenceWordIndex, sequenceColumnIndex, True, somaActivationFromLastSegmentKeys)
	else:
		columnIndices, featureIndices, activationValues = GIAANNcmn_predictionBeamSearch.calculateSelectionActivationDistribution(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, constraintState, connectedColumnsConstraint, connectedColumnsFeatureMap, sequenceWordIndex, sequenceColumnIndex, True)
	if(columnIndices is not None and featureIndices is not None and activationValues is not None and columnIndices.numel() > 0 and featureIndices.numel() > 0 and activationValues.numel() > 0):
		targetWord = getInferenceTargetWord(tokensSequence, conceptMask, sequenceWordIndex)
		totalActivation = 0.0
		targetActivation = 0.0
		for activationIndex in range(columnIndices.shape[0]):
			columnIndex = int(columnIndices[activationIndex].item())
			featureIndex = int(featureIndices[activationIndex].item())
			activationValue = float(activationValues[activationIndex].item())
			# Biased time penalties can drive activations negative; these contribute zero probability mass.
			if(activationValue < 0.0):
				activationValue = 0.0
			if(activationValue == 0.0):
				continue
			candidateWord = getInferenceCandidateWord(databaseNetworkObject, columnIndex, featureIndex)
			totalActivation += activationValue
			if(candidateWord == targetWord):
				targetActivation += activationValue
		if(totalActivation > 0.0):
			targetProbability = targetActivation / totalActivation
	return targetProbability

if(inferenceOnlyRetainPredictedTargetObservedColumn):
	def loadObservedColumnInference(databaseNetworkObject, observedColumnsDict, conceptIndex, sequenceWordIndex):
		lemma = databaseNetworkObject.conceptColumnsList[conceptIndex]
		observedColumn = GIAANNcmn_databaseNetwork.loadOrCreateObservedColumn(databaseNetworkObject, conceptIndex, lemma, sequenceWordIndex, deviceLoadColumnInference, deviceLoadColumnInferenceCopy)
		if(inferenceOnlyRetainPredictedTargetObservedColumn):
			if(observedColumnsDict is None):
				raise RuntimeError("loadObservedColumnInference error: observedColumnsDict is None")
			observedColumnsDict.clear()
		observedColumnsDict[lemma] = observedColumn
		return observedColumn
	
# Define the SequenceObservedColumnsInferencePrediction class
class SequenceObservedColumnsInferencePrediction:
	def __init__(self, databaseNetworkObject, observedColumnsDict, observedColumnsSequenceWordIndexDict):
		#note cs may be slightly longer than number of unique columns in the sequence, if there are multiple instances of the same concept/noun lemma in the sequence
	
		self.databaseNetworkObject = databaseNetworkObject
		
		self.observedColumnsDict = observedColumnsDict	# key: lemma, value: ObservedColumn
		self.observedColumnsSequenceWordIndexDict = observedColumnsSequenceWordIndexDict	# key: sequence word index, value: ObservedColumn
		
		self.cs2 = len(databaseNetworkObject.conceptColumnsDict)
		self.fs2 = len(databaseNetworkObject.conceptFeaturesDict)
		return
		

def buildAllowedColumnsLookup(conceptColumnsIndices, totalColumns):
	if(conceptColumnsIndices is None or conceptColumnsIndices.numel() == 0):
		return None
	allowedColumnsList = []
	seenColumns = set()
	for columnValue in conceptColumnsIndices.cpu().tolist():
		if(columnValue < 0 or columnValue >= totalColumns):
			continue
		if(columnValue not in seenColumns):
			allowedColumnsList.append(columnValue)
			seenColumns.add(columnValue)
	if(len(allowedColumnsList) == 0):
		return None
	device = conceptColumnsIndices.device
	dtype = conceptColumnsIndices.dtype
	return pt.tensor(allowedColumnsList, dtype=dtype, device=device)

def activatedNodesAreReferenceSetDelimiters(databaseNetworkObject, conceptColumnsFeatureIndices):
	if(conceptColumnsFeatureIndices is None):
		return False
	if(conceptColumnsFeatureIndices.numel() == 0):
		return False
	flattenedFeatureIndices = conceptColumnsFeatureIndices.reshape(-1)
	if(flattenedFeatureIndices.numel() == 0):
		return False
	for featureIndexTensor in flattenedFeatureIndices:
		featureIndex = featureIndexTensor.item()
		if(not GIAANNcmn_databaseNetwork.isFeatureIndexReferenceSetDelimiterDeterministic(databaseNetworkObject, featureIndex)):
			return False
	return True

def activatedNodesAreProbabilisticReferenceSetDelimiters(databaseNetworkObject, conceptColumnsFeatureIndices):
	if(conceptColumnsFeatureIndices is None):
		return False
	if(conceptColumnsFeatureIndices.numel() == 0):
		return False
	flattenedFeatureIndices = conceptColumnsFeatureIndices.reshape(-1)
	if(flattenedFeatureIndices.numel() == 0):
		return False
	for featureIndexTensor in flattenedFeatureIndices:
		featureIndex = featureIndexTensor.item()
		if(not GIAANNcmn_databaseNetwork.isFeatureIndexReferenceSetDelimiterProbabilistic(databaseNetworkObject, featureIndex)):
			return False
	return True


if(predictionColumnsMustActivateConceptFeature):
	def initialiseConceptActivationState(conceptColumnIndex, conceptColumnFeatureIndex):
		printe("predictionColumnsMustActivateConceptFeature is incomplete")
		initialState = set()
		result = updateConceptActivationState(initialState, conceptColumnIndex, conceptColumnFeatureIndex)
		return result

	def updateConceptActivationState(conceptActivationState, conceptColumnIndex, conceptColumnFeatureIndex):
		printe("predictionColumnsMustActivateConceptFeature is incomplete")
		result = conceptActivationState
		if(result is None):
			result = set()
		if(conceptColumnIndex is not None and conceptColumnFeatureIndex is not None):
			result.add(int(conceptColumnIndex))
		return result

	def enforceConceptFeaturePredictionOrder(conceptColumnIndex, conceptColumnFeatureIndex, conceptActivationState):
		printe("predictionColumnsMustActivateConceptFeature is incomplete")
		conceptColumnIndexActivation = conceptColumnIndex
		conceptColumnFeatureIndexActivation = conceptColumnFeatureIndex
		if(resultColumnIndex is not None and resultFeatureIndex is not None):
			localState = conceptActivationState or set()
			if(int(resultColumnIndex) not in localState):
				localState.add(int(resultColumnIndex))
		#return conceptColumnIndexActivation, conceptColumnFeatureIndexActivation

if not drawSequenceObservedColumns:
	class SequenceObservedColumnsDraw:
		def __init__(self, databaseNetworkObject, observedColumnsDict):
			self.databaseNetworkObject = databaseNetworkObject
			self.observedColumnsDict = observedColumnsDict

def processConceptWordsInference(sequenceObservedColumns, sequenceIndex, sequence, sequenceSeed, sequencePredict, numSeedTokens, sequenceRaw):
	if(optimiseInferenceCPUthreads and not useGPUdense and not useGPUsparse):
		if(not isinstance(inferenceCPUthreads, int) or isinstance(inferenceCPUthreads, bool) or inferenceCPUthreads < inferenceCPUthreadsMinimum):
			raise RuntimeError(inferenceCPUthreadsInvalid)
		originalThreads = pt.get_num_threads()
		try:
			pt.set_num_threads(min(originalThreads, inferenceCPUthreads))
			result = processConceptWordsInferenceSequence(sequenceObservedColumns, sequenceIndex, sequence, sequenceSeed, sequencePredict, numSeedTokens, sequenceRaw)
		finally:
			pt.set_num_threads(originalThreads)
	else:
		result = processConceptWordsInferenceSequence(sequenceObservedColumns, sequenceIndex, sequence, sequenceSeed, sequencePredict, numSeedTokens, sequenceRaw)
	return result

def processConceptWordsInferenceSequence(sequenceObservedColumns, sequenceIndex, sequence, sequenceSeed, sequencePredict, numSeedTokens, sequenceRaw):
	if(inferenceUpgradeReadout):
		GIAANNcmn_predictionUpgrades.initialiseSequence(sequenceObservedColumns.databaseNetworkObject)
	if(inferenceContextLikelihood):
		GIAANNcmn_predictionContextLikelihood.initialiseContextLikelihoodSequence(sequenceObservedColumns.databaseNetworkObject)
	if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures):
		GIAANNcmn_predictionPoolTransitions.validatePooledTransitionConfiguration(sequenceObservedColumns.databaseNetworkObject)
	if(printHeaderDuringInferencePredict):
		print("processConceptWordsInference:")
	if(useTrainDuringInference and drawNetworkDuringInference):
		raise RuntimeError("processConceptWordsInference error: drawNetworkDuringInference is not supported with useTrainDuringInference transient inference activations")

	sequenceWordIndex = 0

	tokensSequence = GIAANNnlp_sequenceTokens.getTokens(sequence)
	if(inferenceUpgradePrefixOnlyEvaluation):
		tokensSequence = GIAANNnlp_observableAnchors.neutralTokens(sequenceObservedColumns.databaseNetworkObject, tokensSequence)
	inferenceSuccessfulPredictionMask = None
	if(useTrainDuringInference):
		inferenceSuccessfulPredictionMask = createInferenceSuccessfulPredictionMask(tokensSequence)
	addInferenceTop1AccuracyBitsPerByteBytes(sequencePredict)
	conceptMask, conceptIndices, numberConcepts = GIAANNnlp_sequenceConcepts.createConceptMask(sequenceObservedColumns, tokensSequence)
	if(trainDendriticBranchesPredictionErrorCorrection):
		if(executionMode == dendriticCorrectionTrainMode):
			GIAANNcmn_dendriticPredictionErrorCorrection.prepareSequence(sequenceObservedColumns, tokensSequence, conceptMask)
	groundedAnswerTokenIndex = None
	if(inferenceReportGroundedAccuracy):
		groundedAnswerTokenIndex = GIAANNnlp_groundedEval.getInferenceGroundedAnswerTokenIndexForSequence(sequenceIndex, tokensSequence, conceptMask, numSeedTokens)

	numPredictionTokens = len(sequencePredict)	#set numPredictionTokens (dynamic)
				
	#identify first activated column(s) in seed phase:
	kcMax = 1	#not used
	initialContextWordIndex = 0		#use first seed token as the context for the first prediction
	initialContextWordIndex = max(0, min(initialContextWordIndex, len(tokensSequence)-1))
	targetPreviousColumnIndex, targetNextColumnIndex, targetFeatureIndex = GIAANNcmn_databaseNetwork.getTokenConceptFeatureIndexTensor(sequenceObservedColumns, tokensSequence, conceptMask, initialContextWordIndex, kcMax)
	conceptColumnIndex = int(targetPreviousColumnIndex)
	conceptColumnFeatureIndex = int(targetFeatureIndex)
	conceptActivationState = None
	deactivatedNeuronState = None
	if(inferenceLeakyIntegrateAndFire):
		if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures and inferenceDeactivateSomaUponPrediction):
			deactivatedNeuronState = set()
	databaseNetworkObject = sequenceObservedColumns.databaseNetworkObject
	if(useTrainDuringInference):
		if(multipleDendriticBranchesBinaryTree):
			if(not multipleDendriticBranchesBinaryTreeDepthSelectMostActivatedRootBranches):
				raise RuntimeError("processConceptWordsInference error: multipleDendriticBranchesBinaryTree requires root-branch selection during useTrainDuringInference")
			databaseNetworkObject.multipleDendriticBranchesBinaryTreeInferenceActivation = None
		if(inferenceDuringTrainAdjustSynapseStrength):
			initialiseInferenceDuringTrainConnectionsActive(databaseNetworkObject)
	if(useTrainDuringInference):
		globalFeatureNeuronsActivation = createInferenceTransientGlobalFeatureNeuronsProperty(databaseNetworkObject)
	else:
		globalFeatureNeuronsActivation = databaseNetworkObject.globalFeatureNeurons[databaseNetworkObject.arrayIndexPropertiesActivationIndex]
	if(debugInferenceMaxSegmentsPropagation):
		globalFeatureNeuronsActivation = GIAANNcmn_predictionActivate.limitInferenceSegmentInputs(globalFeatureNeuronsActivation)
	globalFeatureNeuronsTime = None
	if(inferenceUseNeuronFeaturePropertiesTime):
		if(useTrainDuringInference):
			globalFeatureNeuronsTime = createInferenceTransientGlobalFeatureNeuronsProperty(databaseNetworkObject)
		else:
			globalFeatureNeuronsTime = databaseNetworkObject.globalFeatureNeurons[databaseNetworkObject.arrayIndexPropertiesTimeIndex]
	if(predictionColumnsMustActivateConceptFeature):
		conceptActivationState = initialiseConceptActivationState(conceptColumnIndex, conceptColumnFeatureIndex)
	observedColumnsDict = sequenceObservedColumns.observedColumnsDict  # key: lemma, value: ObservedColumn	#every observed column in inference (seed and prediction phases)
	if(inferenceOnlyRetainPredictedTargetObservedColumn):
		observedColumnsDict = {}
	seedTokensProcessed = 0
	predictionTokensProcessed = 0
	inferenceTerminatedPrematurely = False

	try:
		#seed first tokens;
		for wordSeedIndex in range(numSeedTokens):
			sequenceWordIndex = wordSeedIndex
			wordPredictionIndex = wordSeedIndex
			featurePredictionTargetMatch, conceptColumnIndexNext, conceptColumnFeatureIndexNext, conceptActivationState, globalFeatureNeuronsActivation, globalFeatureNeuronsTime = processColumnInferencePrediction(sequenceObservedColumns, sequenceIndex, observedColumnsDict, wordPredictionIndex, sequenceWordIndex, tokensSequence, conceptColumnIndex, conceptColumnFeatureIndex, conceptMask, conceptActivationState, deactivatedNeuronState, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, seedPhase=True, groundedAnswerTokenIndex=groundedAnswerTokenIndex)
			conceptColumnIndex = int(conceptColumnIndexNext)
			conceptColumnFeatureIndex = int(conceptColumnFeatureIndexNext)
			seedTokensProcessed += 1
			addInferenceTop1AccuracyCount(featurePredictionTargetMatch, True)

		#predict next tokens;
		for wordPredictionIndex in range(numPredictionTokens):
			sequenceWordIndex = numSeedTokens + wordPredictionIndex
			featurePredictionTargetMatch, conceptColumnIndexNext, conceptColumnFeatureIndexNext, conceptActivationState, globalFeatureNeuronsActivation, globalFeatureNeuronsTime = processColumnInferencePrediction(sequenceObservedColumns, sequenceIndex, observedColumnsDict, wordPredictionIndex, sequenceWordIndex, tokensSequence, conceptColumnIndex, conceptColumnFeatureIndex, conceptMask, conceptActivationState, deactivatedNeuronState, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, groundedAnswerTokenIndex=groundedAnswerTokenIndex)
			conceptColumnIndex = int(conceptColumnIndexNext)
			conceptColumnFeatureIndex = int(conceptColumnFeatureIndexNext)
			predictionTokensProcessed += 1
			addInferenceTop1AccuracyCount(featurePredictionTargetMatch, False)
			if(useTrainDuringInference):
				inferenceSuccessfulPredictionMask[sequenceWordIndex] = featurePredictionTargetMatch
			if(not featurePredictionTargetMatch):
				if(debugWarningInferenceOnPredictionTargetMismatch):
					print("warning: featurePredictionTargetMatch=False")
				if(debugTerminateInferenceOnPredictionTargetMismatch):
					print("debugTerminateInferenceOnPredictionTargetMismatch: prematurely terminating inference")
					inferenceTerminatedPrematurely = True
					break
	except GIAANNcmn_predictionConstraints.InferenceStopSequenceNoPredictionCandidatesAvailable:
		inferenceTerminatedPrematurely = True
	if(inferenceTerminatedPrematurely and printInferenceTop1AccuracyBitsPerByte):
		raise RuntimeError("processConceptWordsInference error: BPB requires inference to evaluate every token in the sequence")
	if(inferenceTerminatedPrematurely):
		addInferenceTop1AccuracyCountPadding(numSeedTokens, numPredictionTokens, seedTokensProcessed, predictionTokensProcessed)
	if(inferenceReportGroundedAccuracy):
		recordInferenceGroundedAbstentionIfRequired(sequenceIndex, tokensSequence, conceptMask, groundedAnswerTokenIndex)
	if(debugPrintTotalInferenceTokens):
		GIAANNcmn_debug.addTotalInferenceTokens(seedTokensProcessed, predictionTokensProcessed)
	if(drawNetworkDuringInference):
		databaseNetworkObject.globalFeatureNeurons = GIAANNcmn_sparseTensors.replaceAllSparseTensorElementsAtFirstDimIndex(databaseNetworkObject.globalFeatureNeurons, globalFeatureNeuronsActivation, databaseNetworkObject.arrayIndexPropertiesActivationIndex)
		if(inferenceUseNeuronFeaturePropertiesTime):
			databaseNetworkObject.globalFeatureNeurons = GIAANNcmn_sparseTensors.replaceAllSparseTensorElementsAtFirstDimIndex(databaseNetworkObject.globalFeatureNeurons, globalFeatureNeuronsTime, databaseNetworkObject.arrayIndexPropertiesTimeIndex)
	if(useTrainDuringInference):
		if(multipleDendriticBranchesBinaryTree):
			databaseNetworkObject.multipleDendriticBranchesBinaryTreeInferenceActivation = globalFeatureNeuronsActivation.coalesce()
	return inferenceSuccessfulPredictionMask

def createInferenceTransientGlobalFeatureNeuronsProperty(databaseNetworkObject):
	result = None
	if(databaseNetworkObject is None):
		raise RuntimeError("createInferenceTransientGlobalFeatureNeuronsProperty error: databaseNetworkObject is None")
	if(databaseNetworkObject.c < 0 or databaseNetworkObject.f < 0):
		raise RuntimeError("createInferenceTransientGlobalFeatureNeuronsProperty error: database dimensions must be non-negative")
	result = GIAANNcmn_sparseTensors.createEmptySparseTensor((multipleDendriticBranchesNumber, arrayNumberOfSegments, databaseNetworkObject.c, databaseNetworkObject.f))
	return result

def initialiseInferenceDuringTrainConnectionsActive(databaseNetworkObject):
	result = None
	if(inferenceDuringTrainAdjustSynapseStrength):
		if(not useTrainDuringInference or executionMode!="trainDuringInference"):
			raise RuntimeError("initialiseInferenceDuringTrainConnectionsActive error: requires executionMode trainDuringInference")
		if(databaseNetworkObject is None):
			raise RuntimeError("initialiseInferenceDuringTrainConnectionsActive error: databaseNetworkObject is None")
		if(databaseNetworkObject.c < 0 or databaseNetworkObject.f < 0):
			raise RuntimeError("initialiseInferenceDuringTrainConnectionsActive error: database dimensions must be non-negative")
		GIAANNcmn_inferenceDuringTrain.initialiseConnectionsActive(databaseNetworkObject)
	return result

def createInferenceSuccessfulPredictionMask(tokensSequence):
	result = None
	if(tokensSequence is None):
		raise RuntimeError("createInferenceSuccessfulPredictionMask error: tokensSequence is None")
	result = pt.zeros((len(tokensSequence),), dtype=pt.bool)
	return result

def recordInferenceGroundedAbstentionIfRequired(sequenceIndex, tokensSequence, conceptMask, groundedAnswerTokenIndex):
	if(groundedAnswerTokenIndex is None):
		raise RuntimeError("recordInferenceGroundedAbstentionIfRequired error: groundedAnswerTokenIndex must not be None")
	if(not GIAANNnlp_groundedEval.hasInferenceGroundedPredictionBeenRecorded(sequenceIndex)):
		if(groundedAnswerTokenIndex >= len(tokensSequence)):
			raise RuntimeError("recordInferenceGroundedAbstentionIfRequired error: groundedAnswerTokenIndex out of range")
		targetWord = getInferenceTargetWord(tokensSequence, conceptMask, groundedAnswerTokenIndex)
		GIAANNnlp_groundedEval.recordInferenceGroundedPrediction(sequenceIndex, groundedAnswerTokenIndex, targetWord, closedWorldGroundedNoPredictionWord, False, groundedAnswerTokenIndex)
	return

def processColumnInferencePrediction(sequenceObservedColumns, sequenceIndex, observedColumnsDict, wordPredictionIndex, sequenceWordIndex, tokensSequence, conceptColumnIndex, conceptColumnFeatureIndex, conceptMask, conceptActivationState, deactivatedNeuronState, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, seedPhase=False, groundedAnswerTokenIndex=None):
	
	#intialise function variables;
	databaseNetworkObject = sequenceObservedColumns.databaseNetworkObject
	if(inferenceUpgradePrefixOnlyEvaluation):
		sequenceObservedColumns, tokensSequence, conceptMask = GIAANNnlp_observableAnchors.stepView(sequenceObservedColumns, tokensSequence, conceptMask, sequenceWordIndex, seedPhase)
	if(inferenceUpgradeReadout and sequenceWordIndex > upgradeZero):
		databaseNetworkObject.upgradeReadout.observe(databaseNetworkObject, int(conceptColumnIndex), int(conceptColumnFeatureIndex), seedPhase)
	debugTimeStart = None
	debugTimeLast = None
	predictionCandidatesAvailable = True
	if(useContextRoutedBranches):
		import GIAANNcmn_contextRoutedBranches
		GIAANNcmn_contextRoutedBranches.prepareInference(databaseNetworkObject, tokensSequence[:sequenceWordIndex])
	if(inferenceContextLikelihood):
		GIAANNcmn_predictionContextLikelihood.prepareContextLikelihoodStep(databaseNetworkObject, sequenceWordIndex)
	if(conceptColumnIndex is None or conceptColumnFeatureIndex is None):
		raise RuntimeError("processColumnInferencePrediction error: expected single concept/feature prediction pair")
	if(inferenceColumnLikelihood):
		GIAANNcmn_predictionColumnLikelihood.prepareColumnLikelihoodStep(databaseNetworkObject, sequenceWordIndex, int(conceptColumnIndex))
	if(inferenceReviewPatch15TokenTransitionPrior):
		databaseNetworkObject.inferenceLIFTokenPriorSource = (int(conceptColumnIndex), int(conceptColumnFeatureIndex))
	if(globalFeatureNeuronsActivation is None):
		raise RuntimeError("processColumnInferencePrediction error: globalFeatureNeuronsActivation is None")
	conceptColumnIndexTensor = pt.tensor([int(conceptColumnIndex)], dtype=pt.long)
	conceptColumnFeatureIndexTensor = pt.tensor([int(conceptColumnFeatureIndex)], dtype=pt.long)
	conceptColumnIndexActivation = int(conceptColumnIndex)
	conceptColumnFeatureIndexActivation = int(conceptColumnFeatureIndex)
	conceptColumnIndexTensorActivation = conceptColumnIndexTensor
	conceptColumnFeatureIndexTensorActivation = conceptColumnFeatureIndexTensor
	
	if(predictionEnsureConnectedToPreviousPrediction):
		if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
			if(not (seedPhase and enforceDirectConnectionsIgnoreSeed)):
				ensurePredictionStateAvailable(conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, sequenceWordIndex, wordPredictionIndex, tokensSequence, "no connected context available before prediction")

	#burst the initial seed in the sequence;
	globalFeatureNeuronsActivation = activateInitialSeedPredictionIfRequired(sequenceWordIndex, conceptColumnIndex, conceptColumnFeatureIndex, globalFeatureNeuronsActivation)
	
	if(trainDendriticBranchesPredictionErrorCorrection):
		#This learner requires inferenceStrengthLookupBypass; avoid copying the whole unused count tensor at every token.
		globalFeatureNeuronsStrength = None
	else:
		globalFeatureNeuronsStrength = databaseNetworkObject.globalFeatureNeurons[databaseNetworkObject.arrayIndexPropertiesStrengthIndex]
	if(inferenceInferMissingFeatures):
		inferMissingFeature = False
		trainedMissingFeatureSourceColumnIndices = None
		activeMissingFeatureSourceColumns = None
		activeMissingFeatureSourceFeatures = None
		activeMissingFeatureConstraintSourceColumns = None
		activeMissingFeatureConstraintSourceFeatures = None
		missingFeatureObservedPropagationRestored = False
		missingFeatureSourceIsSeed = sequenceWordIndex > arrayIndexSegmentFirst and (seedPhase or wordPredictionIndex == arrayIndexSegmentFirst)
		if(inferenceInferMissingFeaturesAllObservedTokens):
			#The incoming source pair is the previous selected prediction or target; never substitute a target token here.
			missingFeatureSourceIsSeed = sequenceWordIndex > arrayIndexSegmentFirst
		if(missingFeatureSourceIsSeed):
			trainedMissingFeatureSourceColumnIndices = GIAANNcmn_predictionInferMissingFeatures.getTrainedMissingFeatureSourceColumnIndices(databaseNetworkObject, globalFeatureNeuronsStrength, conceptColumnIndex, conceptColumnFeatureIndex)
			inferMissingFeature = trainedMissingFeatureSourceColumnIndices is not None
			if(inferenceInferMissingFeaturesSemantic and inferenceInferMissingFeaturesSemanticPrePropagationContext and inferMissingFeature):
				databaseNetworkObject.inferenceSemanticCandidateState = globalFeatureNeuronsActivation.clone()
			if(inferenceInferMissingFeaturesUpdate8RequireActiveProxySignal and not inferenceInferMissingFeaturesUpdate7UsePersistedSourceConnections and inferMissingFeature and trainedMissingFeatureSourceColumnIndices.numel() == arrayIndexSegmentFirst):
				inferMissingFeature = False
	if(inferenceUseNeuronFeaturePropertiesTime and globalFeatureNeuronsTime is None):
		raise RuntimeError("processColumnInferencePrediction error: globalFeatureNeuronsTime is None while inferenceUseNeuronFeaturePropertiesTime")
	sequenceColumnIndex = None
	if(inferenceUseNeuronFeaturePropertiesTime):
		if(useSANIcolumns or useSANIfeaturesAndColumns):
			sequenceColumnIndex = GIAANNcmn_predictionActivate.calculateSequenceColumnIndex(conceptMask, sequenceWordIndex)
	globalFeatureConnectionsActivation = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		somaActivationFromLastSegmentKeys = initialiseLeakyIntegrateAndFireSomaActivationKeys(globalFeatureNeuronsActivation, sequenceWordIndex, conceptColumnIndex, conceptColumnFeatureIndex)

	#set constraintModePrediction;
	allowedColumnsConstraint, constraintModePrediction = calculatePredictionColumnConstraints(databaseNetworkObject, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, seedPhase)
	
	#set predictionEnsureConnectedToPreviousPrediction connectedColumnsConstraint/connectedColumnsFeatureMap;
	if(inferenceInferMissingFeatures and inferMissingFeature):
		connectedColumnsConstraint = None
		connectedColumnsFeatureMap = None
	else:
		connectedColumnsConstraint, connectedColumnsFeatureMap = calculateConnectedColumnsConstraint(databaseNetworkObject, observedColumnsDict, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, sequenceWordIndex, wordPredictionIndex, tokensSequence, seedPhase)
	if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures):
		pooledConnectedColumnsConstraint = GIAANNcmn_predictionPoolTransitions.calculatePooledTransitionConnectedColumnsConstraint(databaseNetworkObject, observedColumnsDict, conceptColumnIndex, conceptColumnFeatureIndex, connectedColumnsConstraint, sequenceWordIndex, seedPhase)
		
	if(inferenceReviewPatch2PreserveSelfTransitions):
		reviewSourceActivationState = None
	if(sequenceWordIndex > 0):
		#set conceptColumnIndexActivation/conceptColumnFeatureIndexActivation;
		conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, conceptColumnIndexTensorActivation, conceptColumnFeatureIndexTensorActivation = calculateConceptActivationTarget(conceptColumnIndex, conceptColumnFeatureIndex, conceptActivationState)
		#populate sequence observed columns;
		sequenceObservedColumnsPrediction = createSequenceObservedColumnsPrediction(databaseNetworkObject, observedColumnsDict, conceptColumnIndex, sequenceWordIndex)
		#propagate LIF activations/decrement legacy activations;
		if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
			globalFeatureNeuronsActivation, somaActivationFromPropagatedLastSegmentKeys = GIAANNcmn_predictionActivate.propagateLeakyIntegrateAndFireActivationsEnforceLastSegment(globalFeatureNeuronsActivation)
			if(trainDendriticBranchesPredictionErrorCorrection):
				if(executionMode == dendriticCorrectionTrainMode):
					GIAANNcmn_dendriticPredictionErrorCorrection.recordEvent(databaseNetworkObject, dendriticCorrectionPropagate)
			if(enforceDirectConnectionsSANI):
				somaActivationFromLastSegmentKeys = pt.empty((arrayIndexSegmentFirst,), dtype=pt.long, device=globalFeatureNeuronsActivation.device)
			else:
				somaActivationFromLastSegmentKeys = somaActivationFromPropagatedLastSegmentKeys
			if(inferenceReviewPatch12RetainContextWithoutOutgoingSource):
				if(connectedColumnsConstraint is not None and connectedColumnsConstraint.numel() == arrayIndexSegmentFirst):
					#Retain only context arriving at the soma on this step; do not admit stale soma activity.
					somaActivationFromLastSegmentKeys = somaActivationFromPropagatedLastSegmentKeys
				if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures and not predictionEnsureConnectedToPreviousPrediction):
					if(pooledConnectedColumnsConstraint is not None and pooledConnectedColumnsConstraint.numel() == arrayIndexSegmentFirst):
						somaActivationFromLastSegmentKeys = somaActivationFromPropagatedLastSegmentKeys
		else:
			globalFeatureNeuronsActivation = decrementGlobalFeatureActivationsForPrediction(globalFeatureNeuronsActivation)
		if(inferenceReviewPatch2PreserveSelfTransitions):
			if(inferenceLeakyIntegrateAndFire and not (inferenceInferMissingFeatures and inferMissingFeature)):
				reviewSourceActivationState = globalFeatureNeuronsActivation.clone()
				globalFeatureNeuronsActivation = GIAANNcmn_predictionActivate.resetReviewNeuronActivations(globalFeatureNeuronsActivation, int(conceptColumnIndex), int(conceptColumnFeatureIndexActivation))
				if(trainDendriticBranchesPredictionErrorCorrection):
					if(executionMode == dendriticCorrectionTrainMode):
						GIAANNcmn_dendriticPredictionErrorCorrection.recordEvent(databaseNetworkObject, dendriticCorrectionReset, int(conceptColumnIndex), int(conceptColumnFeatureIndexActivation))
		#set activationSequenceWordIndex/activationSequenceColumnIndex;
		activationSequenceWordIndex, activationSequenceColumnIndex = calculateActivationSequenceIndices(sequenceWordIndex, sequenceColumnIndex, conceptMask)
		#process features (activate global neurons based on connection targets);
		if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
			if(inferenceInferMissingFeatures and inferMissingFeature):
				if(conceptColumnFeatureIndexActivation != conceptColumnFeatureIndex):
					raise RuntimeError("processColumnInferencePrediction error: missing-feature inference requires the activation feature to equal the selected feature")
				globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, somaActivationFromLastSegmentKeys, activeMissingFeatureSourceColumns, activeMissingFeatureSourceFeatures, activeMissingFeatureConstraintSourceColumns, activeMissingFeatureConstraintSourceFeatures, missingFeaturePropagationApplied = GIAANNcmn_predictionInferMissingFeatures.processMissingFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnFeatureIndexActivation, trainedMissingFeatureSourceColumnIndices, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex)
				if(inferenceInferMissingFeaturesUpdate8RequireActiveProxySignal and not missingFeaturePropagationApplied):
					if(inferenceReviewPatch2PreserveSelfTransitions):
						globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, somaActivationFromLastSegmentKeys = processFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex, reviewSourceActivationState=reviewSourceActivationState)
					else:
						globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, somaActivationFromLastSegmentKeys = processFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex)
					inferMissingFeature = False
					missingFeatureObservedPropagationRestored = True
			else:
				if(inferenceReviewPatch2PreserveSelfTransitions):
					globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, somaActivationFromLastSegmentKeys = processFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex, reviewSourceActivationState=reviewSourceActivationState)
				else:
					globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, somaActivationFromLastSegmentKeys = processFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex)
		else:
			if(inferenceInferMissingFeatures and inferMissingFeature):
				if(conceptColumnFeatureIndexActivation != conceptColumnFeatureIndex):
					raise RuntimeError("processColumnInferencePrediction error: missing-feature inference requires the activation feature to equal the selected feature")
				globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, activeMissingFeatureSourceColumns, activeMissingFeatureSourceFeatures, activeMissingFeatureConstraintSourceColumns, activeMissingFeatureConstraintSourceFeatures, missingFeaturePropagationApplied = GIAANNcmn_predictionInferMissingFeatures.processMissingFeaturePredictionActivations(databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnFeatureIndexActivation, trainedMissingFeatureSourceColumnIndices, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex)
				if(inferenceInferMissingFeaturesUpdate8RequireActiveProxySignal and not missingFeaturePropagationApplied):
					if(inferenceReviewPatch2PreserveSelfTransitions):
						globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime = processFeaturePredictionActivations(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex, reviewSourceActivationState=reviewSourceActivationState)
					else:
						globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime = processFeaturePredictionActivations(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex)
					inferMissingFeature = False
					missingFeatureObservedPropagationRestored = True
			else:
				if(inferenceReviewPatch2PreserveSelfTransitions):
					globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime = processFeaturePredictionActivations(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex, reviewSourceActivationState=reviewSourceActivationState)
				else:
					globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, globalFeatureNeuronsTime = processFeaturePredictionActivations(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex)
		if(inferenceInferMissingFeatures and inferenceInferMissingFeaturesUpdate8RequireActiveProxySignal and missingFeatureObservedPropagationRestored):
			connectedColumnsConstraint, connectedColumnsFeatureMap = calculateConnectedColumnsConstraint(databaseNetworkObject, observedColumnsDict, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, sequenceWordIndex, wordPredictionIndex, tokensSequence, seedPhase)
		if(inferenceInferMissingFeatures and inferMissingFeature and len(activeMissingFeatureConstraintSourceColumns) > arrayIndexSegmentFirst):
			missingFeatureSourceColumnIndicesTensor, missingFeatureSourceFeatureIndicesTensor = GIAANNcmn_predictionInferMissingFeatures.buildMissingFeatureSourceTensors(activeMissingFeatureConstraintSourceColumns, activeMissingFeatureConstraintSourceFeatures, conceptColumnIndexTensor.device)
			connectedColumnsConstraint, connectedColumnsFeatureMap = calculateConnectedColumnsConstraint(databaseNetworkObject, observedColumnsDict, missingFeatureSourceColumnIndicesTensor, missingFeatureSourceFeatureIndicesTensor, sequenceWordIndex, wordPredictionIndex, tokensSequence, seedPhase)
			if(inferenceInferMissingFeaturesSemantic and inferenceInferMissingFeaturesSemanticProjectColumns and connectedColumnsConstraint is not None):
				connectedColumnsConstraint, connectedColumnsFeatureMap = GIAANNcmn_predictionInferMissingFeatures.GIAANNnlp_predictionSemantic.buildSemanticDonorConstraints(databaseNetworkObject, observedColumnsDict, activeMissingFeatureConstraintSourceColumns, activeMissingFeatureConstraintSourceFeatures, connectedColumnsConstraint)
			if(inferenceInferMissingFeaturesSemantic and inferenceReviewPatch13poolTransitionsFromSimilarFeatures and not inferenceInferMissingFeaturesSemanticPreferPooledTransitions):
				# A contextual donor signal takes precedence over the unconditional pooled-token prediction.
				pooledConnectedColumnsConstraint = None
	else:
		#activation targets have already been activated
		sequenceObservedColumnsPrediction = SequenceObservedColumnsDraw(databaseNetworkObject, observedColumnsDict)

	targetProbability = None
	if(printInferenceTop1AccuracyBitsPerByte and not seedPhase and sequenceWordIndex == 0):
		if(inferenceReviewPatch11ProspectiveColumnScoring):
			targetProbability = calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, selectedColumnIndex=int(conceptColumnIndex))
		elif(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
			targetProbability = calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys)
		else:
			targetProbability = calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap)

	#deactivate previously predicted neurons;
	if(inferenceReviewPatch2PreserveSelfTransitions):
		globalFeatureNeuronsActivation, conceptActivationState = deactivatePredictedNeuronActivations(globalFeatureNeuronsActivation, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, conceptColumnFeatureIndexTensorActivation, conceptColumnIndex, conceptColumnFeatureIndex, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, conceptActivationState, activationAlreadyReset=reviewSourceActivationState is not None)
	else:
		globalFeatureNeuronsActivation, conceptActivationState = deactivatePredictedNeuronActivations(globalFeatureNeuronsActivation, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, conceptColumnFeatureIndexTensorActivation, conceptColumnIndex, conceptColumnFeatureIndex, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, conceptActivationState)
	if(inferenceLeakyIntegrateAndFire):
		if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures and inferenceDeactivateSomaUponPrediction):
			if(deactivatedNeuronState is None):
				raise RuntimeError("processColumnInferencePrediction error: deactivatedNeuronState is required for prediction-driven LIF soma deactivation")
			deactivatedNeuronState.add((int(conceptColumnIndexTensor.squeeze().item()), int(conceptColumnFeatureIndexTensorActivation.squeeze().item())))
	if(inferenceInferMissingFeatures and inferMissingFeature):
		if(inferenceInferMissingFeaturesUpdate6RetainCandidateActivations):
			pass
		else:
			for missingFeatureSourceColumnIndex, missingFeatureSourceFeatureIndex in zip(activeMissingFeatureSourceColumns, activeMissingFeatureSourceFeatures):
				missingFeatureSourceColumnIndexTensor = pt.tensor([missingFeatureSourceColumnIndex], dtype=pt.long, device=globalFeatureNeuronsActivation.device)
				missingFeatureSourceFeatureIndexTensor = pt.tensor([missingFeatureSourceFeatureIndex], dtype=pt.long, device=globalFeatureNeuronsActivation.device)
				globalFeatureNeuronsActivation, conceptActivationState = deactivatePredictedNeuronActivations(globalFeatureNeuronsActivation, missingFeatureSourceColumnIndexTensor, missingFeatureSourceFeatureIndexTensor, missingFeatureSourceFeatureIndexTensor, missingFeatureSourceColumnIndex, missingFeatureSourceFeatureIndex, missingFeatureSourceColumnIndex, missingFeatureSourceFeatureIndex, conceptActivationState)

	if(printInferenceTop1AccuracyBitsPerByte and not seedPhase):
		if(sequenceWordIndex > 0):
			if(inferenceReviewPatch11ProspectiveColumnScoring):
				targetProbability = calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, selectedColumnIndex=int(conceptColumnIndex))
			elif(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
				targetProbability = calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys)
			else:
				targetProbability = calculateInferenceTargetProbability(databaseNetworkObject, globalFeatureNeuronsActivation, globalFeatureNeuronsTime, tokensSequence, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap)
		addInferenceTop1AccuracyBitsPerByteProbability(targetProbability)
	
	if(trainDendriticBranchesPredictionErrorCorrection):
		if(executionMode == dendriticCorrectionTrainMode):
			if(not (inferenceReviewPatch2PreserveSelfTransitions and reviewSourceActivationState is not None)):
				GIAANNcmn_dendriticPredictionErrorCorrection.recordEvent(databaseNetworkObject, dendriticCorrectionReset, int(conceptColumnIndex), int(conceptColumnFeatureIndexActivation))
			if(not seedPhase):
				GIAANNcmn_dendriticPredictionErrorCorrection.recordPrediction(sequenceObservedColumns, globalFeatureNeuronsActivation, sequenceWordIndex, int(conceptColumnIndex), allowedColumnsConstraint, constraintModePrediction, somaActivationFromLastSegmentKeys)
	#select next prediction column/feature;
	if(seedPhase):
		#seedPhase;
		conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, globalFeatureNeuronsActivation, predictionCandidatesAvailable = selectNextColumnFeatureSeedPhase(sequenceObservedColumns, databaseNetworkObject, globalFeatureNeuronsActivation, tokensSequence, conceptMask, sequenceWordIndex, wordPredictionIndex, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap)
	else:	
		#predictionPhase;
		if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures):
			conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable = selectNextColumnFeaturePredictionPhase(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys if algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive" else None, conceptColumnIndex, deactivatedNeuronState, sourceColumnIndex=conceptColumnIndex, sourceFeatureIndex=conceptColumnFeatureIndex, pooledConnectedColumnsConstraint=pooledConnectedColumnsConstraint)
		elif(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
			if(useSANIcolumns or useSANIfeaturesAndColumns):
				conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable = selectNextColumnFeaturePredictionPhase(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, conceptColumnIndex, deactivatedNeuronState, sourceColumnIndex=conceptColumnIndex, sourceFeatureIndex=conceptColumnFeatureIndex)
			else:
				conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable = selectNextColumnFeaturePredictionPhase(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, None, deactivatedNeuronState, sourceColumnIndex=conceptColumnIndex, sourceFeatureIndex=conceptColumnFeatureIndex)
		elif(inferenceLeakyIntegrateAndFire and (useSANIcolumns or useSANIfeaturesAndColumns)):
			conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable = selectNextColumnFeaturePredictionPhase(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, None, conceptColumnIndex, deactivatedNeuronState, sourceColumnIndex=conceptColumnIndex, sourceFeatureIndex=conceptColumnFeatureIndex)
		else:
			conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable = selectNextColumnFeaturePredictionPhase(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, None, None, deactivatedNeuronState, sourceColumnIndex=conceptColumnIndex, sourceFeatureIndex=conceptColumnFeatureIndex)
	if(conceptColumnIndexPred is None or conceptColumnFeatureIndexPred is None):
		GIAANNcmn_predictionConstraints.raiseOrStopPredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, "no prediction candidates available")
	if(inferenceUpgradeBindUntrainedSource):
		conceptColumnIndexNext = GIAANNcmn_predictionUpgrades.bindUntrainedSource(databaseNetworkObject, conceptColumnIndexNext, conceptColumnFeatureIndexNext)
	if(inferenceLeakyIntegrateAndFire and (useSANIcolumns or useSANIfeaturesAndColumns)):
		globalFeatureNeuronsActivation = advanceLeakyIntegrateAndFireColumnActivationsForSelectedNextNeuron(globalFeatureNeuronsActivation, conceptColumnIndex, conceptColumnIndexNext)
		if(trainDendriticBranchesPredictionErrorCorrection):
			if(executionMode == dendriticCorrectionTrainMode and int(conceptColumnIndexNext) != int(conceptColumnIndex)):
				GIAANNcmn_dendriticPredictionErrorCorrection.recordEvent(databaseNetworkObject, dendriticCorrectionAdvance)
	if(inferenceLeakyIntegrateAndFire):
		if(inferenceDecrementActivationsSoma):
			globalFeatureNeuronsActivation = GIAANNcmn_predictionActivate.decrementLeakyIntegrateAndFireSomaActivation(globalFeatureNeuronsActivation)
			if(trainDendriticBranchesPredictionErrorCorrection):
				if(executionMode == dendriticCorrectionTrainMode):
					GIAANNcmn_dendriticPredictionErrorCorrection.recordEvent(databaseNetworkObject, dendriticCorrectionDecay)

	#calculate featurePredictionTargetMatch; 
	featurePredictionTargetMatch, targetWord, predictedWord, targetColumnName, predictedColumnName = calculateInferencePredictionMatch(tokensSequence, sequenceWordIndex, conceptMask, databaseNetworkObject, conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable)
	if(inferenceReportGroundedAccuracy):
		GIAANNnlp_groundedEval.recordInferenceGroundedPrediction(sequenceIndex, sequenceWordIndex, targetWord, predictedWord, predictionCandidatesAvailable, groundedAnswerTokenIndex)

	#print prediction; 
	if(printPredictionsDuringInferencePredict):
		print("\t sequenceWordIndex = ", sequenceWordIndex, ", wordPredictionIndex = ", wordPredictionIndex, ", targetWord = ", targetWord, ", predictedWord = ", predictedWord, ", targetColumn = ", targetColumnName, ", predictedColumn = ", predictedColumnName)

	if(inferenceBurstAllPredictionsOrTargetsInSequence):
		globalFeatureNeuronsActivation = activateSelectedFeatureNeuronAfterPredictionPhase(seedPhase, globalFeatureNeuronsActivation, conceptColumnIndexNext, conceptColumnFeatureIndexNext)

	#load predicted feature observed column; 
	if(inferenceOnlyRetainPredictedTargetObservedColumn):
		if(conceptColumnIndexPred is None):
			raise RuntimeError("processColumnInferencePrediction error: predicted columns required for inferenceOnlyRetainPredictedTargetObservedColumn")
		loadObservedColumnInference(databaseNetworkObject, observedColumnsDict, int(conceptColumnIndexPred), sequenceWordIndex)
	
	#draw network; 
	if(drawNetworkDuringInference):
		#FUTURE: convert globalFeatureNeuronsActivation back to globalFeatureNeurons for draw
		databaseNetworkObject.globalFeatureNeurons = GIAANNcmn_sparseTensors.replaceAllSparseTensorElementsAtFirstDimIndex(databaseNetworkObject.globalFeatureNeurons, globalFeatureNeuronsActivation, databaseNetworkObject.arrayIndexPropertiesActivationIndex)
		if(inferenceUseNeuronFeaturePropertiesTime):
			databaseNetworkObject.globalFeatureNeurons = GIAANNcmn_sparseTensors.replaceAllSparseTensorElementsAtFirstDimIndex(databaseNetworkObject.globalFeatureNeurons, globalFeatureNeuronsTime, databaseNetworkObject.arrayIndexPropertiesTimeIndex)
		GIAANNcmn_databaseNetworkDraw.visualizeGraph(sequenceObservedColumnsPrediction, True, save=drawNetworkDuringInferenceSave, fileName=drawNetworkDuringInferenceSaveFilenamePrepend+generateDrawSequenceIndex(sequenceWordIndex))
	if(GIAANNcmn_debug.debugPrintGPUramUsage):
		if(executionMode=="inference"):
			GIAANNcmn_debug.debugPrintRamUsage("processColumnInferencePrediction", "sequenceIndex = " + str(sequenceIndex) + ", sequenceWordIndex = " + str(sequenceWordIndex) + ", wordPredictionIndex = " + str(wordPredictionIndex) + ", seedPhase = " + str(seedPhase))
	return featurePredictionTargetMatch, conceptColumnIndexNext, conceptColumnFeatureIndexNext, conceptActivationState, globalFeatureNeuronsActivation, globalFeatureNeuronsTime

def initialiseLeakyIntegrateAndFireSomaActivationKeys(globalFeatureNeuronsActivation, sequenceWordIndex, conceptColumnIndex, conceptColumnFeatureIndex):
	result = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		if(globalFeatureNeuronsActivation is None or not globalFeatureNeuronsActivation.is_sparse):
			raise RuntimeError("initialiseLeakyIntegrateAndFireSomaActivationKeys error: globalFeatureNeuronsActivation must be sparse")
		result = pt.empty((arrayIndexSegmentFirst,), dtype=pt.long, device=globalFeatureNeuronsActivation.device)
		if(printInferenceTop1AccuracyBitsPerByte and sequenceWordIndex == arrayIndexSegmentFirst):
			conceptColumnIndex = int(conceptColumnIndex)
			conceptColumnFeatureIndex = int(conceptColumnFeatureIndex)
			maxConcepts = globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireConceptDimension]
			maxFeatures = globalFeatureNeuronsActivation.shape[inferenceLeakyIntegrateAndFireFeatureDimension]
			if(conceptColumnIndex < arrayIndexSegmentFirst or conceptColumnIndex >= maxConcepts or conceptColumnFeatureIndex < arrayIndexSegmentFirst or conceptColumnFeatureIndex >= maxFeatures):
				raise RuntimeError("initialiseLeakyIntegrateAndFireSomaActivationKeys error: seed neuron index is out of range")
			branchIndices = pt.as_tensor(inferenceLeakyIntegrateAndFireSomaBranchIndex, dtype=pt.long, device=globalFeatureNeuronsActivation.device).reshape(-1)
			columnIndices = pt.as_tensor(conceptColumnIndex, dtype=pt.long, device=globalFeatureNeuronsActivation.device).reshape(-1)
			featureIndices = pt.as_tensor(conceptColumnFeatureIndex, dtype=pt.long, device=globalFeatureNeuronsActivation.device).reshape(-1)
			result = GIAANNcmn_predictionActivate.calculateLeakyIntegrateAndFireBranchColumnFeatureKeys(branchIndices, columnIndices, featureIndices, int(maxConcepts), int(maxFeatures))
	else:
		raise RuntimeError("initialiseLeakyIntegrateAndFireSomaActivationKeys error: requires inferenceLeakyIntegrateAndFire enforceLastSegmentMustBeActive")
	return result

def advanceLeakyIntegrateAndFireColumnActivationsForSelectedNextNeuron(globalFeatureNeuronsActivation, conceptColumnIndex, conceptColumnIndexNext):
	result = None
	if(inferenceLeakyIntegrateAndFire and (useSANIcolumns or useSANIfeaturesAndColumns)):
		if(conceptColumnIndex is None or conceptColumnIndexNext is None):
			raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivationsForSelectedNextNeuron error: selected column indices must not be None")
		result = globalFeatureNeuronsActivation
		if(int(conceptColumnIndexNext) != int(conceptColumnIndex)):
			result = GIAANNcmn_predictionActivate.advanceLeakyIntegrateAndFireColumnActivations(result)
	else:
		raise RuntimeError("advanceLeakyIntegrateAndFireColumnActivationsForSelectedNextNeuron error: requires inferenceLeakyIntegrateAndFire with column segments")
	return result

def activateSelectedFeatureNeuronAfterPredictionPhase(seedPhase, globalFeatureNeuronsActivation, conceptColumnIndexNext, conceptColumnFeatureIndexNext):
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	if(inferenceBurstAllPredictionsOrTargetsInSequence):
		if(inferenceLeakyIntegrateAndFire or not seedPhase):
			if(conceptColumnIndexNext is None or conceptColumnFeatureIndexNext is None):
				raise RuntimeError("activateSelectedFeatureNeuronAfterPredictionPhase error: selected column/feature is required")
			globalFeatureNeuronsActivationResult = activateSeedPredictionSegments(globalFeatureNeuronsActivationResult, conceptColumnIndexNext, conceptColumnFeatureIndexNext)
	return globalFeatureNeuronsActivationResult

def ensurePredictionStateAvailable(conceptColumnsIndices, conceptColumnsFeatureIndices, sequenceWordIndex, wordPredictionIndex, tokensSequence, reason):
	if(conceptColumnsIndices is None or conceptColumnsIndices.numel() == 0):
		GIAANNcmn_predictionConstraints.raisePredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, reason + " (missing concept columns)")
	if(conceptColumnsFeatureIndices is None or conceptColumnsFeatureIndices.numel() == 0):
		GIAANNcmn_predictionConstraints.raisePredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, reason + " (missing column features)")

def activateSeedPredictionSegments(globalFeatureNeuronsActivation, conceptColumnIndex, conceptColumnFeatureIndex):
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	if(not globalFeatureNeuronsActivation.is_sparse):
		raise RuntimeError("activateSeedPredictionSegments error: globalFeatureNeuronsActivation must be sparse")
	if(useSANI):
		if(inferenceLeakyIntegrateAndFire):
			segmentIndices = pt.tensor([arrayIndexSegmentSoma], dtype=pt.long, device=globalFeatureNeuronsActivation.device)
		else:
			if(algorithmMatrixSANImethod=="enforceActivationAcrossSegments"):
				if(algorithmMatrixSANIenforceRequirement!="enforceAnySegmentMustBeActive" and algorithmMatrixSANIenforceRequirement!="enforceLastSegmentMustBeActive" and algorithmMatrixSANIenforceRequirement!="enforceAllSegmentsMustBeActive"):
					raise RuntimeError("activateSeedPredictionSegments error: algorithmMatrixSANIenforceRequirement is invalid")
				if(algorithmMatrixSANIenforceRequirement=="enforceAllSegmentsMustBeActive" or enforceSequentialActivation):
					if(enforceActivationAcrossSegmentsIgnoreInternalColumn):
						lastSegmentConstraint = segmentDistances.adjacentColumnSegment
					else:
						lastSegmentConstraint = arrayIndexSegmentLast
					segmentIndices = pt.arange(arrayIndexSegmentFirst, lastSegmentConstraint+1, dtype=pt.long, device=globalFeatureNeuronsActivation.device)
				else:
					segmentIndices = pt.tensor([arrayIndexSegmentLast], dtype=pt.long, device=globalFeatureNeuronsActivation.device)
			elif(algorithmMatrixSANImethod=="doNotEnforceActivationAcrossSegments"):
				segmentIndices = pt.tensor([arrayIndexSegmentLast], dtype=pt.long, device=globalFeatureNeuronsActivation.device)
			else:
				raise RuntimeError("activateSeedPredictionSegments error: algorithmMatrixSANImethod is invalid")
	else:
		segmentIndices = pt.tensor([arrayIndexSegmentFirst], dtype=pt.long, device=globalFeatureNeuronsActivation.device)
	branchIndex = arrayIndexSegmentFirst
	if(patchMultipleDendriticBranchesBurstActivationBranch):
		if(multipleDendriticBranches):
			# Keep forced and learned activation on the same branch so single-branch deactivation clears both.
			branchIndex = GIAANNcmn_predictionActivate.selectActivatedBranchIndex(globalFeatureNeuronsActivation, int(conceptColumnIndex), int(conceptColumnFeatureIndex))
	branchIndices = pt.full_like(segmentIndices, branchIndex)
	if(multipleDendriticBranchesBinaryTree):
		branchDivisors = pt.pow(pt.full_like(segmentIndices, multipleDendriticBranchesBinaryTreeBranchingFactor), segmentIndices)
		branchIndices = pt.div(branchIndices, branchDivisors, rounding_mode="floor")
	columnIndices = pt.full_like(segmentIndices, int(conceptColumnIndex))
	featureIndices = pt.full_like(segmentIndices, int(conceptColumnFeatureIndex))
	updateIndices = pt.stack([branchIndices, segmentIndices, columnIndices, featureIndices], dim=0)
	burstActivation = j1
	if(inferenceLeakyIntegrateAndFire):
		burstActivation = max(j1, inferenceLeakyIntegrateAndFireSomaActivationThreshold)
	updateValues = pt.full((segmentIndices.shape[0],), burstActivation, dtype=globalFeatureNeuronsActivation.dtype, device=globalFeatureNeuronsActivation.device)
	if(optimiseInferenceSparseBurst):
		globalFeatureNeuronsActivationResult = GIAANNcmn_predictionSparse.addInferenceSparseSingleActivation(globalFeatureNeuronsActivation, updateIndices, updateValues)
	else:
		updateTensor = pt.sparse_coo_tensor(updateIndices, updateValues, size=globalFeatureNeuronsActivation.size(), dtype=globalFeatureNeuronsActivation.dtype, device=globalFeatureNeuronsActivation.device)
		globalFeatureNeuronsActivationResult = (globalFeatureNeuronsActivation.coalesce() + updateTensor).coalesce()
	return globalFeatureNeuronsActivationResult


def activateInitialSeedPredictionIfRequired(sequenceWordIndex, conceptColumnIndex, conceptColumnFeatureIndex, globalFeatureNeuronsActivation):
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	#burst the initial seed in the sequence;
	if(sequenceWordIndex == 0):
		#activate source token (incremental seed during train)
			#if(wordPredictionIndex == 1) will reactivate first seed token column feature (as it was not saved during wordPredictionIndex==0)
		globalFeatureNeuronsActivationResult = activateSeedPredictionSegments(globalFeatureNeuronsActivationResult, conceptColumnIndex, conceptColumnFeatureIndex)
	return globalFeatureNeuronsActivationResult

def calculatePredictionColumnConstraints(databaseNetworkObject, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, seedPhase):
	#set constraintModePrediction;
	allowedColumnsConstraint = None
	constraintModePrediction = None
	probabilisticDelimiterActive = False
	if(conceptColumnsDelimitByPOS):
		if(conceptColumnFeatureIndexTensor is not None and conceptColumnFeatureIndexTensor.numel() > 0):
			probabilisticDelimiterActive = activatedNodesAreProbabilisticReferenceSetDelimiters(databaseNetworkObject, conceptColumnFeatureIndexTensor)
		allowedColumnsConstraint = buildAllowedColumnsLookup(conceptColumnIndexTensor, databaseNetworkObject.c)
		if(allowedColumnsConstraint is not None and allowedColumnsConstraint.numel() > 0):
			if(conceptColumnFeatureIndexTensor is None or conceptColumnFeatureIndexTensor.numel() == 0):
				constraintModePrediction = "internal"
			else:
				isDelimiterNode = activatedNodesAreReferenceSetDelimiters(databaseNetworkObject, conceptColumnFeatureIndexTensor)
				if(isDelimiterNode):
					constraintModePrediction = "delimiter"
				else:
					if(probabilisticDelimiterActive):
						constraintModePrediction = None
					else:
						constraintModePrediction = "internal"
	else:
		printe("conceptColumnsDelimitByPOS is required")
	if(seedPhase and constraintModePrediction == "delimiter"):
		constraintModePrediction = None
	return allowedColumnsConstraint, constraintModePrediction

def calculateConnectedColumnsConstraint(databaseNetworkObject, observedColumnsDict, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, sequenceWordIndex, wordPredictionIndex, tokensSequence, seedPhase):
	#set predictionEnsureConnectedToPreviousPrediction connectedColumnsConstraint/connectedColumnsFeatureMap;
	connectedColumnsConstraint = None
	connectedColumnsFeatureMap = None
	if(predictionEnsureConnectedToPreviousPrediction and (inferenceSeedNetwork and sequenceWordIndex > 0) and not (seedPhase and enforceDirectConnectionsIgnoreSeed)):
		#limit prediction candidates to columns directly connected to previously predicted nodes
		connectedColumnsConstraint, connectedColumnsFeatureMap = GIAANNcmn_predictionConstraints.buildConnectedColumnsLookupFromPrediction(databaseNetworkObject, observedColumnsDict, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor)
	if(predictionEnsureConnectedToPreviousPrediction and (inferenceSeedNetwork and sequenceWordIndex > 0) and connectedColumnsConstraint is not None and connectedColumnsConstraint.numel() == 0 and inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
		if(inferenceReviewPatch12RetainContextWithoutOutgoingSource and inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
			pass	#The selection stage still raises if no eligible context candidate remains.
		elif((inferenceReviewPatch13poolTransitionsFromSimilarFeatures or inferencePoolObservedTokenOnAbstention or inferenceUpgradeReadout) and not seedPhase):
			pass	#Try shared trained transitions before the normal no-candidate handling.
		else:
			GIAANNcmn_predictionConstraints.raiseOrStopPredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, "previous prediction has no outgoing connections")
	return connectedColumnsConstraint, connectedColumnsFeatureMap

def calculateConceptActivationTarget(conceptColumnIndex, conceptColumnFeatureIndex, conceptActivationState):
	#set conceptColumnIndexActivation/conceptColumnFeatureIndexActivation;
	conceptColumnIndexActivation = conceptColumnIndex
	conceptColumnFeatureIndexActivation = conceptColumnFeatureIndex
	if(predictionColumnsMustActivateConceptFeature):
		conceptColumnIndexActivation, conceptColumnFeatureIndexActivation = enforceConceptFeaturePredictionOrder(conceptColumnIndex, conceptColumnFeatureIndex, conceptActivationState)
	conceptColumnIndexTensorActivation = pt.tensor([int(conceptColumnIndexActivation)], dtype=pt.long)
	conceptColumnFeatureIndexTensorActivation = pt.tensor([int(conceptColumnFeatureIndexActivation)], dtype=pt.long)
	return conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, conceptColumnIndexTensorActivation, conceptColumnFeatureIndexTensorActivation

def createSequenceObservedColumnsPrediction(databaseNetworkObject, observedColumnsDict, conceptColumnIndex, sequenceWordIndex):
	#populate sequence observed columns;
	if(inferenceOnlyRetainPredictedTargetObservedColumn):
		sequenceObservedColumnsPrediction = SequenceObservedColumnsDraw(databaseNetworkObject, observedColumnsDict)
	else:
		# Refresh the observed columns dictionary for each new sequence
		observedColumnsSequenceCandidateIndexDict = {}
		lemma = databaseNetworkObject.conceptColumnsList[int(conceptColumnIndex)]
		# Load observed column from disk or create new one
		if(inferenceReviewPatch8ReuseObservedColumns):
			if(lemma in observedColumnsDict and not deviceLoadColumnInferenceCopy):
				observedColumn = observedColumnsDict[lemma]
				observedColumn.ensureObservedColumnFeatureArraysFeatures(databaseNetworkObject.f)
			else:
				observedColumn = GIAANNcmn_databaseNetwork.loadOrCreateObservedColumn(databaseNetworkObject, int(conceptColumnIndex), lemma, sequenceWordIndex, deviceLoadColumnInference, deviceLoadColumnInferenceCopy)
		else:
			observedColumn = GIAANNcmn_databaseNetwork.loadOrCreateObservedColumn(databaseNetworkObject, int(conceptColumnIndex), lemma, sequenceWordIndex, deviceLoadColumnInference, deviceLoadColumnInferenceCopy)
		observedColumnsDict[lemma] = observedColumn
		observedColumnsSequenceCandidateIndexDict[0] = observedColumn
		sequenceObservedColumnsPrediction = SequenceObservedColumnsInferencePrediction(databaseNetworkObject, observedColumnsDict, observedColumnsSequenceCandidateIndexDict)
	return sequenceObservedColumnsPrediction

def decrementGlobalFeatureActivationsForPrediction(globalFeatureNeuronsActivation):
	#decrement global activations;
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	if(inferenceLeakyIntegrateAndFire):
		globalFeatureNeuronsActivationResult = GIAANNcmn_predictionActivate.propagateLeakyIntegrateAndFireActivations(globalFeatureNeuronsActivationResult)
	elif(inferenceDecrementActivations):
		#decrement activation after each prediction interval
		globalFeatureNeuronsActivationResult = GIAANNcmn_predictionActivate.decrementActivation(globalFeatureNeuronsActivationResult, activationDecrementPerPredictedToken)
		#if(inferenceUseNeuronFeaturePropertiesTime):	#OLD
		#	globalFeatureNeuronsTime = GIAANNcmn_predictionActivate.decrementActivation(globalFeatureNeuronsTime, inferenceUseNeuronFeaturePropertiesTimeDecrement)
	return globalFeatureNeuronsActivationResult

def calculateActivationSequenceIndices(sequenceWordIndex, sequenceColumnIndex, conceptMask):
	#set activationSequenceWordIndex/activationSequenceColumnIndex;
	activationSequenceWordIndex = sequenceWordIndex
	activationSequenceColumnIndex = sequenceColumnIndex
	if(inferenceUseNeuronFeaturePropertiesTime and sequenceWordIndex > 0):
		activationSequenceWordIndex = sequenceWordIndex - 1
		if(activationSequenceWordIndex < 0):
			raise RuntimeError("processColumnInferencePrediction: activationSequenceWordIndex out of range")
		if(useSANIcolumns or useSANIfeaturesAndColumns):
			activationSequenceColumnIndex = GIAANNcmn_predictionActivate.calculateSequenceColumnIndex(conceptMask, activationSequenceWordIndex)
	return activationSequenceWordIndex, activationSequenceColumnIndex

def processFeaturePredictionActivations(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex, reviewSourceActivationState=None):
	#process features (activate global neurons based on connection targets);
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	globalFeatureConnectionsActivationResult = globalFeatureConnectionsActivation
	globalFeatureNeuronsTimeResult = globalFeatureNeuronsTime
	observedColumn = None
	if(inferenceOnlyRetainPredictedTargetObservedColumn):
		sourceConceptIndexValue = int(conceptColumnIndexActivation)
		observedColumn = loadObservedColumnInference(databaseNetworkObject, observedColumnsDict, sourceConceptIndexValue, sequenceWordIndex)
		connectionDevice = globalFeatureNeuronsActivationResult.device
		featureConnections = observedColumn.prepareFeatureConnectionsForSourceFeature(int(conceptColumnFeatureIndexActivation), targetDevice=connectionDevice, createMissing=False)
		if(inferenceReviewPatch2PreserveSelfTransitions):
			globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult = GIAANNcmn_predictionActivate.processFeaturesActivePredict(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, featureConnections, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
		else:
			globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult = GIAANNcmn_predictionActivate.processFeaturesActivePredict(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, featureConnections, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex)
	else:
		if(inferenceReviewPatch2PreserveSelfTransitions):
			globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult = GIAANNcmn_predictionActivate.processFeaturesActivePredictSingle(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, sequenceObservedColumnsPrediction, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
		else:
			globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult = GIAANNcmn_predictionActivate.processFeaturesActivePredictSingle(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, sequenceObservedColumnsPrediction, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex)
		observedColumn = sequenceObservedColumnsPrediction.observedColumnsSequenceWordIndexDict[0]
	if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
		if(inferenceReviewPatch2PreserveSelfTransitions):
			globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult = GIAANNnlp_auxiliaryNeuronsSimilarWords.processAuxiliaryFeaturePredictionActivations(databaseNetworkObject, observedColumn, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
		else:
			globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult = GIAANNnlp_auxiliaryNeuronsSimilarWords.processAuxiliaryFeaturePredictionActivations(databaseNetworkObject, observedColumn, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex)
	return globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult

def processFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumnsDict, sequenceObservedColumnsPrediction, globalFeatureNeuronsActivation, globalFeatureConnectionsActivation, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTime, activationSequenceWordIndex, activationSequenceColumnIndex, sequenceWordIndex, reviewSourceActivationState=None):
	result = None
	if(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
		globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
		globalFeatureConnectionsActivationResult = globalFeatureConnectionsActivation
		globalFeatureNeuronsTimeResult = globalFeatureNeuronsTime
		observedColumn = None
		if(inferenceOnlyRetainPredictedTargetObservedColumn):
			sourceConceptIndexValue = int(conceptColumnIndexActivation)
			observedColumn = loadObservedColumnInference(databaseNetworkObject, observedColumnsDict, sourceConceptIndexValue, sequenceWordIndex)
			connectionDevice = globalFeatureNeuronsActivationResult.device
			featureConnections = observedColumn.prepareFeatureConnectionsForSourceFeature(int(conceptColumnFeatureIndexActivation), targetDevice=connectionDevice, createMissing=False)
			if(inferenceReviewPatch2PreserveSelfTransitions):
				globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys = GIAANNcmn_predictionActivate.processFeaturesActivePredictEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, featureConnections, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
			else:
				globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys = GIAANNcmn_predictionActivate.processFeaturesActivePredictEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, featureConnections, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex)
		else:
			if(inferenceReviewPatch2PreserveSelfTransitions):
				globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys = GIAANNcmn_predictionActivate.processFeaturesActivePredictSingleEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, sequenceObservedColumnsPrediction, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
			else:
				globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys = GIAANNcmn_predictionActivate.processFeaturesActivePredictSingleEnforceLastSegment(databaseNetworkObject, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, sequenceObservedColumnsPrediction, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex)
			observedColumn = sequenceObservedColumnsPrediction.observedColumnsSequenceWordIndexDict[0]
		if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
			if(inferenceReviewPatch2PreserveSelfTransitions):
				globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys = GIAANNnlp_auxiliaryNeuronsSimilarWords.processAuxiliaryFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumn, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex, reviewSourceActivationState=reviewSourceActivationState)
			else:
				globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys = GIAANNnlp_auxiliaryNeuronsSimilarWords.processAuxiliaryFeaturePredictionActivationsEnforceLastSegment(databaseNetworkObject, observedColumn, globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, somaActivationFromLastSegmentKeys, globalFeatureNeuronsTimeResult, activationSequenceWordIndex, activationSequenceColumnIndex)
		result = globalFeatureNeuronsActivationResult, globalFeatureConnectionsActivationResult, globalFeatureNeuronsTimeResult, somaActivationFromLastSegmentKeys
	else:
		raise RuntimeError("processFeaturePredictionActivationsEnforceLastSegment error: requires inferenceLeakyIntegrateAndFire enforceLastSegmentMustBeActive")
	return result

def deactivatePredictedNeuronActivations(globalFeatureNeuronsActivation, conceptColumnIndexTensor, conceptColumnFeatureIndexTensor, conceptColumnFeatureIndexTensorActivation, conceptColumnIndex, conceptColumnFeatureIndex, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation, conceptActivationState, activationAlreadyReset=False):
	#deactivate previously predicted neurons;
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	conceptActivationStateResult = conceptActivationState
	if(inferenceLeakyIntegrateAndFire):
		modifyActivation = inferenceDeactivateSomaUponPrediction or inferenceDeactivateSegmentsUponPrediction or inferenceDeactivateLastColumnSegmentUponPrediction
	else:
		modifyActivation = inferenceDeactivateNeuronsUponPrediction
	if(modifyActivation):
		if(inferenceReviewPatch2PreserveSelfTransitions and activationAlreadyReset):
			pass
		elif(inferenceReviewPatch10LinearNeuronReset and inferenceLeakyIntegrateAndFire):
			globalFeatureNeuronsActivationResult = GIAANNcmn_predictionActivate.resetReviewNeuronActivations(globalFeatureNeuronsActivationResult, int(conceptColumnIndexTensor.squeeze().item()), int(conceptColumnFeatureIndexTensorActivation.squeeze().item()))
		else:
			if(inferenceLeakyIntegrateAndFire):
				indicesToUpdateList = []
				if(inferenceDeactivateSegmentsUponPrediction):
					branchIndices = pt.arange(multipleDendriticBranchesNumber, dtype=pt.long, device=globalFeatureNeuronsActivationResult.device).repeat_interleave(arrayIndexSegmentSoma)
					segmentIndices = pt.arange(arrayIndexSegmentFirst, arrayIndexSegmentSoma, dtype=pt.long, device=globalFeatureNeuronsActivationResult.device).repeat(multipleDendriticBranchesNumber)
					columnIndices = pt.full_like(branchIndices, int(conceptColumnIndexTensor.squeeze().item()))
					featureIndices = pt.full_like(branchIndices, int(conceptColumnFeatureIndexTensorActivation.squeeze().item()))
					indicesToUpdateList.append(pt.stack([branchIndices, segmentIndices, columnIndices, featureIndices], dim=1))
				if(inferenceDeactivateSomaUponPrediction):
					branchIndices = pt.arange(multipleDendriticBranchesNumber, dtype=pt.long, device=globalFeatureNeuronsActivationResult.device)
					segmentIndices = pt.full_like(branchIndices, arrayIndexSegmentSoma)
					columnIndices = pt.full_like(branchIndices, int(conceptColumnIndexTensor.squeeze().item()))
					featureIndices = pt.full_like(branchIndices, int(conceptColumnFeatureIndexTensorActivation.squeeze().item()))
					indicesToUpdateList.append(pt.stack([branchIndices, segmentIndices, columnIndices, featureIndices], dim=1))
				if(inferenceDeactivateLastColumnSegmentUponPrediction and not inferenceDeactivateSegmentsUponPrediction):
					if(not (useSANIcolumns or useSANIfeaturesAndColumns)):
						raise RuntimeError("deactivatePredictedNeuronActivations error: inferenceDeactivateLastColumnSegmentUponPrediction requires LIF column segments")
					branchIndices = pt.arange(multipleDendriticBranchesNumber, dtype=pt.long, device=globalFeatureNeuronsActivationResult.device)
					segmentIndices = pt.full_like(branchIndices, arrayIndexSegmentLastColumn)
					columnIndices = pt.full_like(branchIndices, int(conceptColumnIndexTensor.squeeze().item()))
					featureIndices = pt.full_like(branchIndices, int(conceptColumnFeatureIndexTensorActivation.squeeze().item()))
					indicesToUpdateList.append(pt.stack([branchIndices, segmentIndices, columnIndices, featureIndices], dim=1))
				indicesToUpdate = pt.cat(indicesToUpdateList, dim=0)
			else:
				branchIndex = 0
				if(multipleDendriticBranches):
					branchIndex = GIAANNcmn_predictionActivate.selectActivatedBranchIndex(globalFeatureNeuronsActivationResult, int(conceptColumnIndex), int(conceptColumnFeatureIndex))
				branchTensor = pt.tensor(branchIndex, device=conceptColumnIndexTensor.device)
				if(useSANI):
					if(multipleDendriticBranchesBinaryTree):
						segmentIndices = pt.arange(arrayNumberOfSegments, dtype=pt.long, device=conceptColumnIndexTensor.device)
						branchIndices = pt.full_like(segmentIndices, branchIndex)
						branchDivisors = pt.pow(pt.full_like(segmentIndices, multipleDendriticBranchesBinaryTreeBranchingFactor), segmentIndices)
						binaryTreeBranchIndices = pt.div(branchIndices, branchDivisors, rounding_mode="floor")
						indicesToUpdate = pt.stack([binaryTreeBranchIndices, segmentIndices, conceptColumnIndexTensor.squeeze().expand(arrayNumberOfSegments), conceptColumnFeatureIndexTensorActivation.squeeze().expand(arrayNumberOfSegments)], dim=1)
					else:
						indicesToUpdateList = []
						for segmentIndex in range(arrayNumberOfSegments):
							indexToUpdate = pt.stack([branchTensor, pt.tensor(segmentIndex, device=conceptColumnIndexTensor.device), conceptColumnIndexTensor.squeeze(), conceptColumnFeatureIndexTensorActivation.squeeze()], dim=0)
							indicesToUpdateList.append(indexToUpdate)
						indicesToUpdate = pt.stack(indicesToUpdateList, dim=0)
				else:
					indicesToUpdate = pt.stack([branchTensor, pt.tensor(arrayIndexSegmentFirst, device=conceptColumnIndexTensor.device), conceptColumnIndexTensor.squeeze(), conceptColumnFeatureIndexTensorActivation.squeeze()], dim=0)
			modifier = 0
			globalFeatureNeuronsActivationResult = GIAANNcmn_sparseTensors.modifySparseTensor(globalFeatureNeuronsActivationResult, indicesToUpdate, modifier, multiply=False)
		if(predictionColumnsMustActivateConceptFeature):
			conceptActivationStateResult = updateConceptActivationState(conceptActivationStateResult, conceptColumnIndexActivation, conceptColumnFeatureIndexActivation)
	return globalFeatureNeuronsActivationResult, conceptActivationStateResult

def selectNextColumnFeatureSeedPhase(sequenceObservedColumns, databaseNetworkObject, globalFeatureNeuronsActivation, tokensSequence, conceptMask, sequenceWordIndex, wordPredictionIndex, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap):
	#seedPhase;
	targetPreviousColumnIndex, targetNextColumnIndex, targetFeatureIndex = GIAANNcmn_databaseNetwork.getTokenConceptFeatureIndexTensor(sequenceObservedColumns, tokensSequence, conceptMask, sequenceWordIndex, kcNetwork)
	conceptColumnIndexNext = int(targetPreviousColumnIndex)
	conceptColumnFeatureIndexNext = int(targetFeatureIndex)
	conceptColumnIndexNextTensor = pt.tensor([conceptColumnIndexNext], dtype=pt.long)
	conceptColumnFeatureIndexNextTensor = pt.tensor([conceptColumnFeatureIndexNext], dtype=pt.long)
	if(tokeniserSubword):
		# Subword seeds are observed targets and can cross concept-column boundaries before generation starts.
		conceptColumnIndexNextTensor, conceptColumnFeatureIndexNextTensor = GIAANNcmn_predictionConstraints.applyColumnConstraintToPredictions(databaseNetworkObject, conceptColumnIndexNextTensor, conceptColumnFeatureIndexNextTensor, allowedColumnsConstraint, None, connectedColumnsConstraint, connectedColumnsFeatureMap)
	else:
		conceptColumnIndexNextTensor, conceptColumnFeatureIndexNextTensor = GIAANNcmn_predictionConstraints.applyColumnConstraintToPredictions(databaseNetworkObject, conceptColumnIndexNextTensor, conceptColumnFeatureIndexNextTensor, allowedColumnsConstraint, constraintModePrediction, connectedColumnsConstraint, connectedColumnsFeatureMap)
	if(conceptColumnIndexNextTensor is None or conceptColumnFeatureIndexNextTensor is None or conceptColumnIndexNextTensor.numel() == 0 or conceptColumnFeatureIndexNextTensor.numel() == 0):
		GIAANNcmn_predictionConstraints.raiseOrStopPredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, "no prediction candidates available")
	if(conceptColumnIndexNextTensor.numel() != 1 or conceptColumnFeatureIndexNextTensor.numel() != 1):
		raise RuntimeError("processColumnInferencePrediction error: multiple prediction candidates not supported")
	conceptColumnIndexNext = int(conceptColumnIndexNextTensor.squeeze().item())
	conceptColumnFeatureIndexNext = int(conceptColumnFeatureIndexNextTensor.squeeze().item())
	if(predictionEnsureConnectedToPreviousPrediction and connectedColumnsConstraint is not None):
		if(conceptColumnIndexNext is None):
			GIAANNcmn_predictionConstraints.raiseOrStopPredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, "no connected predictions available for current step")
		if(conceptColumnIndexNext is None):
			GIAANNcmn_predictionConstraints.raiseOrStopPredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, "no connected activations available for next step")
	globalFeatureNeuronsActivationResult = globalFeatureNeuronsActivation
	if(not inferenceLeakyIntegrateAndFire):
		globalFeatureNeuronsActivationResult = activateSeedPredictionSegments(globalFeatureNeuronsActivationResult, conceptColumnIndexNext, conceptColumnFeatureIndexNext)
	conceptColumnIndexPred = conceptColumnIndexNext	#temporarily assign prediction from seed target for print only
	conceptColumnFeatureIndexPred = conceptColumnFeatureIndexNext	#temporarily assign prediction from seed target for print only
	return conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, globalFeatureNeuronsActivationResult, True

def selectNextColumnFeaturePredictionPhase(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys=None, selectedColumnIndex=None, deactivatedNeuronState=None, sourceColumnIndex=None, sourceFeatureIndex=None, pooledConnectedColumnsConstraint=None):
	#predictionPhase;
	predictionCandidatesAvailable = True
	if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures):
		pooledPrediction = GIAANNcmn_predictionPoolTransitions.selectPooledTransition(databaseNetworkObject, sourceColumnIndex, sourceFeatureIndex, pooledConnectedColumnsConstraint)
		if(inferenceReviewPatch12RetainContextWithoutOutgoingSource and not predictionEnsureConnectedToPreviousPrediction):
			if(pooledConnectedColumnsConstraint is not None and pooledConnectedColumnsConstraint.numel() == arrayIndexSegmentFirst):
				# Let patch 12 apply its existing empty-source selection rules when pooling has no continuation.
				connectedColumnsConstraint = pooledConnectedColumnsConstraint
	if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures and pooledPrediction is not None):
		conceptColumnIndexPred, conceptColumnFeatureIndexPred = pooledPrediction
		targetPreviousColumnIndex, targetNextColumnIndex, targetFeatureIndex = GIAANNcmn_databaseNetwork.getTokenConceptFeatureIndexTensor(sequenceObservedColumns, tokensSequence, conceptMask, sequenceWordIndex, kcNetwork)
	else:
		try:
			if(inferenceBeamSearch):
				if(inferenceLeakyIntegrateAndFire and (useSANIcolumns or useSANIfeaturesAndColumns)):
					conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex = GIAANNcmn_predictionBeamSearch.beamSearchPredictNextFeature(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, selectedColumnIndex, deactivatedNeuronState)
				elif(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
					conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex = GIAANNcmn_predictionBeamSearch.beamSearchPredictNextFeature(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, None, deactivatedNeuronState)
				else:
					conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex = GIAANNcmn_predictionBeamSearch.beamSearchPredictNextFeature(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, None, None, deactivatedNeuronState)
				if(inferenceOnlyRetainPredictedTargetObservedColumn and not inferenceOnlyRetainPredictedTargetObservedColumnBeamSearch):
					if(observedColumnsDict is None):
						raise RuntimeError("processColumnInferencePrediction error: observedColumnsDict is None")
					observedColumnsDict.clear()
			else:
				if(inferenceReviewPatch11ProspectiveColumnScoring):
					conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex = GIAANNcmn_predictionBeamSearch.beamSearchSelectSingleStepFeature(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, deactivatedNeuronState, selectedColumnIndex=selectedColumnIndex)
				elif(inferenceLeakyIntegrateAndFire and algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive"):
					conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex = GIAANNcmn_predictionBeamSearch.beamSearchSelectSingleStepFeature(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, somaActivationFromLastSegmentKeys, deactivatedNeuronState)
				else:
					conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex = GIAANNcmn_predictionBeamSearch.beamSearchSelectSingleStepFeature(sequenceObservedColumns, databaseNetworkObject, observedColumnsDict, globalFeatureNeuronsActivation, globalFeatureNeuronsStrength, globalFeatureConnectionsActivation, globalFeatureNeuronsTime, tokensSequence, wordPredictionIndex, sequenceWordIndex, conceptMask, allowedColumnsConstraint, constraintModePrediction, conceptActivationState, connectedColumnsConstraint, connectedColumnsFeatureMap, None, deactivatedNeuronState)
		except GIAANNcmn_predictionConstraints.InferenceStopSequenceNoPredictionCandidatesAvailable:
			pooledPrediction = None
			if(inferencePoolObservedTokenOnAbstention and sequenceWordIndex > arrayIndexSegmentFirst):
				if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures and wordPredictionIndex > arrayIndexSegmentFirst):
					observedToken = GIAANNcmn_predictionPoolTransitions.getPooledTransitionToken(databaseNetworkObject, sourceColumnIndex, sourceFeatureIndex)
				else:
					# The prefix supplies the last observation, including the final seed before free generation.
					previousIndex = sequenceWordIndex - inferencePoolObservedTokenPreviousOffset
					observedToken = tokensSequence[previousIndex].word if tokeniserSubword else getInferenceTargetWord(tokensSequence, conceptMask, previousIndex)
				pooledPrediction = GIAANNcmn_predictionPoolTransitions.selectPooledTransitionOnAbstention(databaseNetworkObject, observedToken)
			if(pooledPrediction is None and inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures and not inferenceUpgradeReadout):
				raise
			targetPreviousColumnIndex, targetNextColumnIndex, targetFeatureIndex = GIAANNcmn_databaseNetwork.getTokenConceptFeatureIndexTensor(sequenceObservedColumns, tokensSequence, conceptMask, sequenceWordIndex, kcNetwork)
			if(pooledPrediction is None):
				predictionCandidatesAvailable = False
				conceptColumnIndexPred = int(targetPreviousColumnIndex)
				conceptColumnFeatureIndexPred = int(targetFeatureIndex)
			else:
				conceptColumnIndexPred, conceptColumnFeatureIndexPred = pooledPrediction
	if(inferenceUpgradeReadout):
		nativeCell = (conceptColumnIndexPred, conceptColumnFeatureIndexPred) if predictionCandidatesAvailable else None
		selection = databaseNetworkObject.upgradeReadout.select(databaseNetworkObject, nativeCell)
		predictionCandidatesAvailable = selection is not None
		if(predictionCandidatesAvailable):
			conceptColumnIndexPred, conceptColumnFeatureIndexPred = selection
		elif(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
			raise GIAANNcmn_predictionConstraints.InferenceStopSequenceNoPredictionCandidatesAvailable(upgradeNoContinuation)
	if(inferenceUpgradePrefixOnlyEvaluation):
		sequenceObservedColumns.revealObservation()
		targetPreviousColumnIndex, targetNextColumnIndex, targetFeatureIndex = GIAANNcmn_databaseNetwork.getTokenConceptFeatureIndexTensor(sequenceObservedColumns, tokensSequence, conceptMask, sequenceWordIndex, kcNetwork)
	if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
		conceptColumnIndexNext = conceptColumnIndexPred	#use prediction as next selected feature
		conceptColumnFeatureIndexNext = conceptColumnFeatureIndexPred	#use prediction as next selected feature
	else:
		targetPreviousColumnIndex, targetNextColumnIndex, targetFeatureIndex = GIAANNcmn_databaseNetwork.getTokenConceptFeatureIndexTensor(sequenceObservedColumns, tokensSequence, conceptMask, sequenceWordIndex, kcNetwork)
		conceptColumnIndexNext = int(targetPreviousColumnIndex)
		conceptColumnFeatureIndexNext = int(targetFeatureIndex)
		if(patchInferenceUseNextTokenTargets):
			#Prediction selection is complete. The observed target must be propagated in its assigned column even when it violates prediction constraints.
			if(conceptColumnIndexNext < patchInferenceUseNextTokenTargetsMinimumIndex or conceptColumnIndexNext >= databaseNetworkObject.c or conceptColumnFeatureIndexNext < patchInferenceUseNextTokenTargetsMinimumIndex or conceptColumnFeatureIndexNext >= databaseNetworkObject.f):
				raise RuntimeError(patchInferenceUseNextTokenTargetsInvalidTarget)
		else:
			conceptColumnIndexNextTensor = pt.tensor([conceptColumnIndexNext], dtype=pt.long)
			conceptColumnFeatureIndexNextTensor = pt.tensor([conceptColumnFeatureIndexNext], dtype=pt.long)
			constraintModeTarget = constraintModePrediction
			if(constraintModeTarget == "delimiter"):
				constraintModeTarget = None
			conceptColumnIndexNextTensor, conceptColumnFeatureIndexNextTensor = GIAANNcmn_predictionConstraints.applyColumnConstraintToPredictions(databaseNetworkObject, conceptColumnIndexNextTensor, conceptColumnFeatureIndexNextTensor, allowedColumnsConstraint, constraintModeTarget, None, None)
			if(conceptColumnIndexNextTensor is None or conceptColumnFeatureIndexNextTensor is None or conceptColumnIndexNextTensor.numel() == 0 or conceptColumnFeatureIndexNextTensor.numel() == 0):
				GIAANNcmn_predictionConstraints.raiseOrStopPredictionConnectivityError(sequenceWordIndex, wordPredictionIndex, tokensSequence, "no prediction candidates available")
			if(conceptColumnIndexNextTensor.numel() != 1 or conceptColumnFeatureIndexNextTensor.numel() != 1):
				raise RuntimeError("processColumnInferencePrediction error: multiple prediction candidates not supported")
			conceptColumnIndexNext = int(conceptColumnIndexNextTensor.squeeze().item())
			conceptColumnFeatureIndexNext = int(conceptColumnFeatureIndexNextTensor.squeeze().item())
		#connected predictions constraint is not applied in target-driven activation
	return conceptColumnIndexPred, conceptColumnFeatureIndexPred, conceptColumnIndexNext, conceptColumnFeatureIndexNext, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable

def calculateInferencePredictionMatch(tokensSequence, sequenceWordIndex, conceptMask, databaseNetworkObject, conceptColumnIndexPred, conceptColumnFeatureIndexPred, targetPreviousColumnIndex, targetNextColumnIndex, predictionCandidatesAvailable):
	#calculate featurePredictionTargetMatch; 
	featurePredictionTargetMatch = False
	targetToken = tokensSequence[sequenceWordIndex]
	targetWord = getInferenceTargetWord(tokensSequence, conceptMask, sequenceWordIndex)
	targetLemma = targetToken.lemma
	targetIsConceptFeature = bool(conceptMask[sequenceWordIndex].item())
	#compare topk column/feature predictions to sequencePredict (target words);
	#implementation limitation; only works with kf = 1;
	predictedWord = None
	predictedColumnName = None
	if(inferenceMeasureAccuracyConceptColumnSpecific):
		columnCount = len(databaseNetworkObject.conceptColumnsList)
		if(not inferenceAccuracyFirstColumnIndex <= targetPreviousColumnIndex < columnCount or (predictionCandidatesAvailable and not inferenceAccuracyFirstColumnIndex <= conceptColumnIndexPred < columnCount)):
			raise IndexError(inferenceAccuracyInvalidColumn)
	if(predictionCandidatesAvailable):
		columnName = databaseNetworkObject.conceptColumnsList[conceptColumnIndexPred]
		observedColumnFeatureIndex = conceptColumnFeatureIndexPred
		predictedIsConceptFeature = (observedColumnFeatureIndex == featureIndexPrimeConceptNeuron)
		if(predictedIsConceptFeature):
			predictedWord = columnName
			if(tokeniserSubword and (tokeniserSubwordColumnIdentificationByConsecutiveNounTokens or tokeniserSubwordColumnIdentificationByLemma)):
				predictedColumnName = columnName
		else:
			predictedWord = databaseNetworkObject.conceptFeaturesList[observedColumnFeatureIndex]
			predictedColumnName = columnName
		if(targetNextColumnIndex is None):
			targetColumnName = databaseNetworkObject.conceptColumnsList[targetPreviousColumnIndex]
		else:
			targetColumnName = databaseNetworkObject.conceptColumnsList[targetPreviousColumnIndex] + "/" + databaseNetworkObject.conceptColumnsList[targetNextColumnIndex]
		if(targetWord == predictedWord):
			featurePredictionTargetMatch = True
		elif(tokeniserSubword and (tokeniserSubwordColumnIdentificationByConsecutiveNounTokens or tokeniserSubwordColumnIdentificationByLemma) and targetIsConceptFeature and predictedIsConceptFeature and conceptColumnIndexPred == int(targetPreviousColumnIndex)):
			featurePredictionTargetMatch = True
		elif(targetIsConceptFeature and predictedIsConceptFeature and targetLemma == predictedColumnName and targetColumnName == predictedColumnName):
			featurePredictionTargetMatch = True
		if(inferenceMeasureAccuracyConceptColumnSpecific):
			predictedColumnName = columnName
			featurePredictionTargetMatch = featurePredictionTargetMatch and int(conceptColumnIndexPred) == int(targetPreviousColumnIndex)
		elif(inferenceReportTokenAccuracyConstrainByColumn and featurePredictionTargetMatch):
			if(predictedColumnName != targetColumnName):
				featurePredictionTargetMatch = False
				#printe("inferenceReportTokenAccuracyConstrainByColumn: featurePredictionTargetMatch=False")
	else:
		predictedWord = "<no prediction>"
		predictedColumnName = "<no prediction>"
		if(targetNextColumnIndex is None):
			targetColumnName = databaseNetworkObject.conceptColumnsList[targetPreviousColumnIndex]
		else:
			targetColumnName = databaseNetworkObject.conceptColumnsList[targetPreviousColumnIndex] + "/" + databaseNetworkObject.conceptColumnsList[targetNextColumnIndex]
	return featurePredictionTargetMatch, targetWord, predictedWord, targetColumnName, predictedColumnName
