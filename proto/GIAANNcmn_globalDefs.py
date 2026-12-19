"""GIAANNcmn_globalDefs.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_globalDefs.py

# Usage:
see GIAANNcmn_globalDefs.py

# Description:
GIA ANN common global Defs

"""

import torch as pt
import math
import sys

bytesPerGiB = 1024 ** 3

if(__name__ == "__main__"):
	sys.modules["GIAANNcmn_globalDefs"] = sys.modules[__name__]


#modality selection;
useModalityNLP = True	#default: True	#orig: True
if(useModalityNLP):
	modalityName = "NLP"
	useModalityOR = False
else:
	#dev only;
	modalityName = "OR"
	useModalityOR = True


#Execution mode selection;
useQuickExecution = True	#intro: True	#default: False
useDefault = False	#default: True
useBenchmark = False	#use benchmark file naming schemes and evals
useAutoresearch = False
useDrawNetworkIndependently = False
useTrainDuringInference = False

inferenceTrainFirstSequences = False	#dependent var
useDefaultsV2 = True	#default: True	#orig: False	#an upgraded set of defaults
if(useQuickExecution):
	executionMode = "inference" 	#mandatory: "inference" (effective trainAndInference but uses a text datafile)
	inferenceTrainFirstSequences = True	#trains first sequences in inference_prompt.txt, performs inference only on last sequence
elif(useDefault):
	executionMode = "trainAndInference"	#default: trainAndInference	#optional: "train/"inference"/"trainAndInference"
elif(useBenchmark):
	executionMode = "inference"	#optional: "train/"inference"/"trainAndInference"
elif(useAutoresearch):
	executionMode = "train"
elif(useDrawNetworkIndependently):
	executionMode = "train"	#default: "train" or "trainAndInference" #set to the execution mode the network was trained on
elif(useTrainDuringInference):
	executionMode = "trainDuringInference"	#optional: "trainDuringInference/"inference"
else:
	raise RuntimeError("execution mode undefined")


#Primary Draw settings:
drawNetworkDuringTrain = False	#default: False  	#network drawing for prototype (not suitable for fast training)
drawNetworkDuringInference = False	#default: False


#Inference settings:
numSeedTokensInference = 8	#default: 5, 8, 12, 16	#this is also set during train phase only so that the derived numberOfSegments always matches inference phase
useInference = True  #mandatory: True	#enable options that support inference mode
if(useInference):
	if(useDefaultsV2):
		inferencePromptPreserveLineSequenceBoundaries = True	#default: True	#process every non-empty inference prompt line as exactly one independent sequence
		inferenceColumnConstraintsAllowExternalPrimeConceptTransitions = True	#default: True	#allow external prime-concept candidates at no-delimiter column transitions
	else:
		inferencePromptPreserveLineSequenceBoundaries = False
		inferenceColumnConstraintsAllowExternalPrimeConceptTransitions = False
	if(inferencePromptPreserveLineSequenceBoundaries):
		inferencePromptExpectedSequencesPerLine = 1
	if(useQuickExecution):
		inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures = True	#default: True
	elif(useDefault):
		inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures = True	#default: True	#orig: True		#True: activate next column features using current prediction
	elif(useBenchmark):
		inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures = False	#default: False	#orig: False	#False: use current target (default top-1 accuracy measurement)
	elif(useAutoresearch):
		inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures = False	#default: False
	elif(useDrawNetworkIndependently):
		inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures = False	#mandatory: False
	elif(useTrainDuringInference):
		inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures = False	#mandatory: False
	if(useDefaultsV2):
		inferenceBurstAllPredictionsOrTargetsInSequence = True	#default: True		#burst selected top-1 prediction/target after every inference step
	else:
		inferenceBurstAllPredictionsOrTargetsInSequence = False	#orig: False
inferenceAddNewFeatures = True	#default: True	#orig: False	#run a controlled expansion pass during inference to add missing columns/features without training updates

if(useQuickExecution):
	useBenchmarkDefaultsEvalTestSet = False	#default: False: eval training-set
elif(useDefault):
	useBenchmarkDefaultsEvalTestSet = True	#default: True: eval test-set
elif(useBenchmark):
	useBenchmarkDefaultsEvalTestSet = False	#default: False/True
elif(useAutoresearch):
	useBenchmarkDefaultsEvalTestSet = True	#default: True: eval test-set
elif(useDrawNetworkIndependently):
	useBenchmarkDefaultsEvalTestSet = True	#N/A
elif(useTrainDuringInference):
	if(executionMode == "trainDuringInference"):
		useBenchmarkDefaultsEvalTrainSet = False	#default: False	#execute executionMode="trainDuringInference" must use inferenceSegmentTiming = "exact" to approximate executionMode = "train"
		useBenchmarkDefaultsEvalTestSet = useBenchmarkDefaultsEvalTrainSet	#alias only
	elif(executionMode == "inference"):
		useBenchmarkDefaultsEvalTestSet = True	#default: True: eval test-set

if(useBenchmarkDefaultsEvalTestSet):
	inferenceEvaluateTestSet = True
else:
	inferenceEvaluateTestSet = False
useBenchmarkDefaultsEvalTestSetOptim = False	#derived var
if(useDefaultsV2):
	inferenceEvaluateTestSetTrainMaxSequences10M = True		#version 2 of eval datasets (1000 sequences) that supports much larger train datasets (10M sequences)	#required if performing test-set eval on database trained with > 3M sequences (based on how the original test-set was generated)
else:
	inferenceEvaluateTestSetTrainMaxSequences10M = False
if(inferenceEvaluateTestSet):
	if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
		useBenchmarkDefaultsEvalTestSetOptim = False	#default: False
	else:
		useBenchmarkDefaultsEvalTestSetOptim = True		#default: True	#orig: False	#higher test-set eval accuracy, but less robustness to hallucination	#recommended for inferenceLeakyIntegrateAndFire

if(useDefaultsV2):
	inferenceLeakyIntegrateAndFire = True	#default: True	#orig: False
else:
	inferenceLeakyIntegrateAndFire = False
if(inferenceLeakyIntegrateAndFire):
	inferenceLeakyIntegrateAndFireSomaSegmentCount = 1	#the soma occupies the final segment of the LIF array
	if(useBenchmarkDefaultsEvalTestSetOptim):
		inferenceLeakyIntegrateAndFireSomaActivationThreshold = 0.008	#default: 0.008	 #optimised for continuous connection-strength activations
	else:
		inferenceLeakyIntegrateAndFireSomaActivationThreshold = 0.004	#orig: 0.004
	inferenceLeakyIntegrateAndFireNeuronTensorRank = 4	#mandatory: branch, segment, concept, feature
	inferenceLeakyIntegrateAndFireBranchDimension = 0	#mandatory
	inferenceLeakyIntegrateAndFireSegmentDimension = 1	#mandatory
	inferenceLeakyIntegrateAndFireConceptDimension = 2	#mandatory
	inferenceLeakyIntegrateAndFireFeatureDimension = 3	#mandatory
	inferenceLeakyIntegrateAndFireSomaBranchIndex = 0	#mandatory: branch used for forced soma activation
	inferenceLeakyIntegrateAndFireSomaActivationByBranchBranchDimension = 0	#mandatory
	inferenceLeakyIntegrateAndFireSomaActivationByBranchConceptDimension = 1	#mandatory
	inferenceLeakyIntegrateAndFireSomaActivationByBranchFeatureDimension = 2	#mandatory
	inferenceLeakyIntegrateAndFireSomaActivationConceptDimension = 0	#mandatory
	inferenceLeakyIntegrateAndFireSomaActivationFeatureDimension = 1	#mandatory
	if(not isinstance(inferenceLeakyIntegrateAndFireSomaActivationThreshold, (int, float)) or isinstance(inferenceLeakyIntegrateAndFireSomaActivationThreshold, bool) or not math.isfinite(inferenceLeakyIntegrateAndFireSomaActivationThreshold) or inferenceLeakyIntegrateAndFireSomaActivationThreshold <= 0.0):
		raise RuntimeError("GIAANNcmn_globalDefs error: inferenceLeakyIntegrateAndFireSomaActivationThreshold must be a finite number > 0")
else:
	if(inferenceEvaluateTestSet):
		if(useDefaultsV2):
			if(useBenchmarkDefaultsEvalTestSetOptim):
				inferenceSegmentTiming = "biased"	#default: biased	#orig: none	#none, biased, exact, seq
				inferenceActivationsType = "intf+c"		#default: intf+c #orig: boolf	#boolf, boolf+c, intf+c
			else:
				inferenceSegmentTiming = "biased"
				inferenceActivationsType = "intf+c"	#"boolf"	#"intf+c" is required with inferenceDecrementActivations
		else:
			if(useBenchmarkDefaultsEvalTestSetOptim):
				inferenceSegmentTiming = "none"
				inferenceActivationsType = "intf+c"
			else:
				inferenceSegmentTiming = "biased"	#default: biased	#none, biased, exact, seq
				inferenceActivationsType = "boolf"		#default: boolf	#boolf, boolf+c, intf+c
	else:
		inferenceSegmentTiming = "exact"	#default: exact	#none, biased, exact, seq
		inferenceActivationsType = "boolf"	#default: boolf	#boolf, boolf+c, intf+c

	if(useDefaultsV2):
		inferenceSegmentTimingMultipicativeBias = True	#default: True	#apply a non-negative multiplicative timing bias instead of the legacy subtractive timing bias when inferenceSegmentTiming="biased"
	else:
		inferenceSegmentTimingMultipicativeBias = False	#orig: False
	if(inferenceSegmentTimingMultipicativeBias):
		inferenceSegmentTimingMultipicativeBiasFactor = 0.9	#default: 0.9	#activation multiplier applied per unit of segment timing error
		if(inferenceSegmentTimingMultipicativeBiasFactor <= 0.0 or inferenceSegmentTimingMultipicativeBiasFactor > 1.0):
			raise RuntimeError("GIAANNcmn_globalDefs error: inferenceSegmentTimingMultipicativeBiasFactor must be within (0, 1]")

inferenceMeasureAccuracyConceptColumnSpecific = False	#default: False	#orig: False	#compares column indices	#require both a token match and the target's assigned concept column for top-1 accuracy
if(inferenceMeasureAccuracyConceptColumnSpecific):
	inferenceAccuracyFirstColumnIndex = 0
	inferenceAccuracyInvalidColumn = "calculateInferencePredictionMatch error: concept column index out of range"
inferenceReportTokenAccuracyConstrainByColumn = False	#default: False	#legacy inferenceMeasureAccuracyConceptColumnSpecific implementation	#compares column names, which can be missing for prime concept predictions.	#legacy comparison by displayed column name

debugMultipleFeaturesAndColumnsPerSegment1 = False
debugMultipleFeaturesAndColumnsPerSegment2 = False
debugMultipleFeaturesAndColumnsPerSegment3 = False
debugInferenceMaxSegmentsPropagation = False


#Database folder;
databaseFolderBaseLocal = "../"	#default: "../"
databaseFolderBaseSSD = "/media/user/ssdpro/GIAANN/"	#default: "/media/user/ssdpro/GIAANN/"
databaseNameBase = "database"	 #"database"	#default: "database"
if(useQuickExecution):
	trainMaxSequences = 10	#N/A: auto generated from inference_prompt.txt.trainAndInference
	databaseFolderBase = databaseFolderBaseLocal
elif(useDefault):
	trainMaxSequences = 5000	#dev: 5000, 200000, 1000000 	#default: 5000	  #adjust as needed	#max sequences for train
	databaseFolderBase = databaseFolderBaseSSD
elif(useBenchmark):
	trainMaxSequences = 100000	#10000, 100000, 400000, 800000, 1600000	#5000, 200000, 1000000
	databaseFolderBase = databaseFolderBaseSSD
elif(useAutoresearch):
	trainMaxSequences = 50000	#5000
	#databaseFolderBase = "../database"
	databaseFolderBase = databaseFolderBaseSSD
elif(useDrawNetworkIndependently):
	trainMaxSequences = 0	#not used
	databaseFolderBase = databaseFolderBaseSSD
	databaseNameBase = "databaseOscar1000-numSeedTokensInference8-useDefaultsV2-inferenceLeakyIntegrateAndFire-sentencePredictionsFalse"
elif(useTrainDuringInference):
	trainMaxSequences = 5000	#slow execution	#5000, 200000
	databaseFolderBase = databaseFolderBaseSSD
if(executionMode == "inference" and not useQuickExecution):
	inferenceRequireExistingDatabase = True	#inference requires a pre-existing trained database folder
else:
	inferenceRequireExistingDatabase = False
inferenceRequireExistingDatabaseError = "prepareDatabaseFilesStartup error: inference requires existing trained databaseFolder = "
inferenceCopyTemplateDatasets = True	#default: True	#copy template dataset files into databaseFolder at startup for all execution modes and database locations
databaseFolderTemplate = databaseFolderBaseLocal + "databaseTemplate/"
databaseFolderTemplateDatasetFileNamePattern = "*.*"
numberEpochs = 1	#default: 1


#randomised segment connection training;
trainRandomSegmentConnectionLearning = False	#default: False	#orig False	#randomly selects outgoing connection target segments to train, excluding direct f connections from random omission
if(trainRandomSegmentConnectionLearning):
	trainRandomSegmentConnectionLearningSparsity = 0.5	#probability of skipping each non-direct connection update in a sequence
	trainRandomSegmentConnectionDimension = 1	#branch, segment, source column, source feature, target column, target feature
	trainRandomSegmentInactive = 0
	trainRandomSegmentInvalidDimension = "Expected the training connection segment axis"
	if(type(trainRandomSegmentConnectionLearningSparsity) not in (int, float) or not 0 <= trainRandomSegmentConnectionLearningSparsity <= 1):
		raise ValueError("trainRandomSegmentConnectionLearningSparsity must be a finite probability in [0, 1]")


#connection pruning;
trainContinuouslyPruneLowConnections = False	#default: False	#orig: False	#prune at the end of training and calibrate the retained context during inference
if(trainContinuouslyPruneLowConnections):
	trainPruneLowConnectionsBudgetScale = round(54000 * (trainMaxSequences / 100000) ** 0.5527242)	#conservative estimate with minimal affect on eval set accuracy (0.01%)	#maximum delayed entries per square root of trained immediate transitions
	trainPruneLowConnectionsCalibrationSupport = 32	#reference for the inference gain, independent of the pruning cutoff
	trainPruneLowConnectionsCalibrationExponent = 2
	trainPruneLowConnectionsPropertyDimension = 0
	trainPruneLowConnectionsSegmentDimension = 2	#property, branch, segment, target concept, target feature
	trainPruneLowConnectionsRank = 5
	trainPruneLowConnectionsZero = 0
	trainPruneLowConnectionsOne = 1
	trainPruneLowConnectionsCPU = "cpu"
	trainPruneLowConnectionsInvalidConfiguration = "Connection pruning requires single-branch strength-only CPU training with additive proximity weights, separate LIF segments and strict ungrouped direct prediction"
	trainPruneLowConnectionsInvalidDiskConfiguration = "Disk-backed pruning requires saved training updates, unrestricted feature loading and database writes"
	trainPruneLowConnectionsInvalidLimit = "Connection pruning requires positive integer budget and calibration parameters and non-negative integer support limits"
	trainPruneLowConnectionsInvalidState = "Connection pruning requires a loaded training database with finite strengths and an immediate transition for each nonempty source"
	trainPruneLowConnectionsSummary = "Pruned {removed} of {total} connections with {events} immediate events, delayed budget {budget}, minimum local support {localMinimum}, minimum column support {columnMinimum}"
	trainPruneLowConnectionsWithinBudget = "No pruning required for {events} immediate events and delayed budget {budget}"
	if(any(type(value) is not int or value < trainPruneLowConnectionsOne for value in (trainPruneLowConnectionsBudgetScale, trainPruneLowConnectionsCalibrationSupport, trainPruneLowConnectionsCalibrationExponent))):
		raise ValueError(trainPruneLowConnectionsInvalidLimit)


#Dendritic branches;
if(useTrainDuringInference):
	trainDendriticBranchesPredictionErrorCorrection = False	#default: False #orig: False	#margin-based local synaptic learning; executionMode="inference" retains the architecture without learning
else:
	trainDendriticBranchesPredictionErrorCorrection = False
if(trainDendriticBranchesPredictionErrorCorrection):
	dendriticCorrectionLearningRate = 0.01	#maximum normalised margin step; provisional 10k tuning, paired with the frozen-inference calibration below
	dendriticCorrectionMargin = 0.1
	dendriticCorrectionZero = 0
	dendriticCorrectionOne = 1
	dendriticCorrectionTwo = 2
	dendriticCorrectionConnectionRank = 5
	dendriticCorrectionTrainMode = "trainDuringInference"
	dendriticCorrectionInferenceMode = "inference"
	dendriticCorrectionCPU = "cpu"
	dendriticCorrectionRequiredSANI = "enforceLastSegmentMustBeActive"
	dendriticCorrectionFloor = "floor"
	dendriticCorrectionPropagate = 0
	dendriticCorrectionAdvance = 1
	dendriticCorrectionDecay = 2
	dendriticCorrectionReset = 3
	dendriticCorrectionSource = 4
	dendriticCorrectionActions = (dendriticCorrectionPropagate, dendriticCorrectionAdvance, dendriticCorrectionDecay, dendriticCorrectionReset, dendriticCorrectionSource)
	dendriticCorrectionTraceAttribute = "dendriticCorrectionTrace"
	dendriticCorrectionUsageAttribute = "dendriticCorrectionBranchUsage"
	dendriticCorrectionInvalidConfiguration = "Dendritic prediction-error correction requires teacher-forced fixed-vocabulary CPU NLP LIF, independent branches, raw linear strength scoring, global neuron storage, and no competing branch learner, beam, auxiliary/proxy sources, count-based readout, strength limits, drawing, or train-time synapse adjustment"
	dendriticCorrectionInvalidParameter = "Dendritic prediction-error correction requires finite positive learning rate/margin and multiplicative decay rates in [0, 1]"
	dendriticCorrectionInvalidTrace = "Dendritic prediction-error correction received an invalid, stale, incomplete, or already consumed sequence trace"
	dendriticCorrectionInvalidTensor = "Dendritic prediction-error correction requires finite non-negative sparse strengths and valid neuron/segment coordinates"
	dendriticCorrectionNoEligibility = "Dendritic prediction-error correction has a margin violation but no causal correct-target synapses; check seed, reset and segment configuration"
	dendriticCorrectionConfigurationLabel = "trainDendriticBranchesPredictionErrorCorrection:"
	dendriticCorrectionLearningRateLabel = "dendriticCorrectionLearningRate:"
	dendriticCorrectionMarginLabel = "dendriticCorrectionMargin:"
useTargetRoutedBranches = False	#default: False	#orig: False	#fixed branch per target cell, independent of context
if(useTargetRoutedBranches):
	targetRoutedBranchesNumber = 8
	targetRoutedBranchesZero = 0
	targetRoutedBranchesOne = 1
	targetRoutedBranchesConnectionRank = 4
	targetRoutedBranchesColumnAxis = 2
	targetRoutedBranchesFeatureAxis = 3
	targetRoutedBranchesSchema = 1
	targetRoutedBranchesModelFile = "targetRoutedBranches.json"
	targetRoutedBranchesEncoding = "utf-8"
	targetRoutedBranchesCreateText = "x"
	targetRoutedBranchesSchemaKey = "schema"
	targetRoutedBranchesCountKey = "branches"
	targetRoutedBranchesVocabularyKey = "vocabulary_sha256"
	targetRoutedBranchesSequencesKey = "sequences"
	targetRoutedBranchesModes = ("train", "inference")
	targetRoutedBranchesInvalidConfiguration = "Target routing requires fresh single-epoch fixed-vocabulary CPU NLP LIF training or teacher-forced inference, independent branches, and no context routing, competing selectors, beam, auxiliary sources, or training during inference"
	targetRoutedBranchesInvalidInput = "Invalid target-routed branch index, tensor, or sequence state"
	targetRoutedBranchesInvalidModel = "Missing, incompatible, or already existing target-routed branch checkpoint"
useContextRoutedBranches = False	#default: False	#orig: False	#experimental ordered-prefix assignment and inference gating of native branches
if(useContextRoutedBranches):
	contextRoutedBranchesNumber = 8
	contextRoutedBranchesLength = 2
	contextRoutedBranchesShared = True
	contextRoutedBranchesRandom = False
	contextRoutedBranchesTrainingConnectionRank = 6
	contextRoutedBranchesSourceConceptAxis = 2
	contextRoutedBranchesSourceFeatureAxis = 3
	contextRoutedBranchesTargetConceptAxis = 4
	contextRoutedBranchesTargetFeatureAxis = 5
	contextRoutedBranchesSelfFilterKey = "same_occurrence_self_connections_filtered"
	contextRoutedBranchesEmptyPayload = b""
	contextRoutedBranchesTrainingAttribute = "contextRoutedBranchesTraining"
	contextRoutedBranchesInferenceAttribute = "contextRoutedBranchesInference"
	inferenceContextRoutedBranchesGating = True
	inferenceContextRoutedBranchesCounts = False	#experimental native occurrence-count readout; did not improve the 10k development result
	contextRoutedBranchesSmoothing = 16.0
	contextRoutedBranchesInferenceMode = "inference"
	contextRoutedBranchesModes = ("train", "inference")
	contextRoutedBranchesGain = 4.0	#selected on 10k development data; eight specialists and two-token prefixes
	contextRoutedBranchesZero = 0
	contextRoutedBranchesOne = 1
	contextRoutedBranchesMaximumLength = 8
	contextRoutedBranchesRequiredSANI = "enforceLastSegmentMustBeActive"
	contextRoutedBranchesDigestBytes = 8
	contextRoutedBranchesTokenBytes = 4
	contextRoutedBranchesBitsPerByte = 8
	contextRoutedBranchesByteOrder = "little"
	contextRoutedBranchesEncoding = "utf-8"
	contextRoutedBranchesModelFile = "contextRoutedBranches.json"
	contextRoutedBranchesSchema = 1
	contextRoutedBranchesSchemaKey = "schema"
	contextRoutedBranchesLengthKey = "length"
	contextRoutedBranchesCountKey = "branches"
	contextRoutedBranchesSharedKey = "shared"
	contextRoutedBranchesRandomKey = "random"
	contextRoutedBranchesVocabularyKey = "vocabulary"
	contextRoutedBranchesSequencesKey = "sequences"
	contextRoutedBranchesInvalidConfiguration = "Context-routed branches require fresh single-epoch fixed-vocabulary CPU NLP LIF training or teacher-forced inference, independent branches, and no self transitions, competing selectors, beam or token-transition prior; likelihood requires a shared branch"
	contextRoutedBranchesInvalidInput = "Invalid context-routed branch input or inconsistent sequence state"
	contextRoutedBranchesInvalidModel = "Missing, incompatible, or already existing context-routed branch model metadata"
if(inferenceLeakyIntegrateAndFire):
	multipleDendriticBranches = False	#default: False	#with inferenceLeakyIntegrateAndFire multiple dendritic branches are not required by default to support repeated column features per sequence (they only add representational capacity)
else:
	multipleDendriticBranches = True	#default: True	#orig: False
if(useContextRoutedBranches):
	multipleDendriticBranches = True
if(trainDendriticBranchesPredictionErrorCorrection):
	multipleDendriticBranches = True
if(useTargetRoutedBranches):
	if(useContextRoutedBranches):
		raise RuntimeError(targetRoutedBranchesInvalidConfiguration)
	multipleDendriticBranches = True
if(multipleDendriticBranches):
	trainSelectMostSimilarBranch = False	#default: True	#orig: False
	trainVerifyConnectionNonexistentAcrossBranches = False	#default: False	#orig: False	#note this is not a stable algorithm. it can result in a scenario where: for a given trained sequence: for given target neuron in that sequence: different segments on different branches likely encode its source connections. this would prevent any given branch from ever being perfectly selected during inference (assuming the same train sequence is prompted during inference).
	multipleDendriticBranchesBinaryTree = False	#default: False	#True: binary tree of dendritic branches, False: independent dendritic branches
	if(trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or useTrainDuringInference or multipleDendriticBranchesBinaryTree or inferenceLeakyIntegrateAndFire):
		multipleDendriticBranchesRandom = True	#mandatory: True	#useTrainDuringInference algorithm has automatic protection against replication of same patterns across multiple branches, so it can better capitalise on randomised branch assignment
	else:
		multipleDendriticBranchesRandom = False	#optional	#default: False #orig: False
	if(trainSelectMostSimilarBranch):
		trainSelectMostSimilarBranchCompareFeatureSegmentsOnly = False	#default: True	#orig: false
		trainSelectMostSimilarBranchThreshold = 0.5
		trainSelectMostSimilarBranchConnectionExistsStrengthThreshold = 0
		trainSelectMostSimilarBranchNoCandidateScore = -1.0
		trainSelectMostSimilarBranchInvalidIndex = -1
		trainSelectMostSimilarBranchMinimumCount = 1
		trainSelectMostSimilarBranchMinimumThreshold = 0.0
		trainSelectMostSimilarBranchMaximumThreshold = 1.0
		trainSelectMostSimilarBranchMaximumConnectionActivation = 1.0
		trainSelectMostSimilarBranchProspectiveConnectionTensorRank = 6
		trainSelectMostSimilarBranchProspectiveConnectionBranchDimension = 0
		trainSelectMostSimilarBranchProspectiveConnectionSegmentDimension = 1
		trainSelectMostSimilarBranchProspectiveConnectionSourceConceptDimension = 2
		trainSelectMostSimilarBranchProspectiveConnectionSourceFeatureDimension = 3
		trainSelectMostSimilarBranchProspectiveConnectionTargetConceptDimension = 4
		trainSelectMostSimilarBranchProspectiveConnectionTargetFeatureDimension = 5
		trainSelectMostSimilarBranchExistingConnectionTensorRank = 6
		trainSelectMostSimilarBranchExistingConnectionPropertyDimension = 0
		trainSelectMostSimilarBranchExistingConnectionBranchDimension = 1
		trainSelectMostSimilarBranchExistingConnectionSegmentDimension = 2
		trainSelectMostSimilarBranchExistingConnectionSourceBucketDimension = 3
		trainSelectMostSimilarBranchExistingConnectionTargetConceptDimension = 4
		trainSelectMostSimilarBranchExistingConnectionTargetFeatureDimension = 5
		if(trainVerifyConnectionNonexistentAcrossBranches):
			raise RuntimeError("GIAANNcmn_globalDefs error: trainSelectMostSimilarBranch and trainVerifyConnectionNonexistentAcrossBranches are mutually exclusive")
		if(multipleDendriticBranchesBinaryTree):
			raise RuntimeError("GIAANNcmn_globalDefs error: trainSelectMostSimilarBranch does not support multipleDendriticBranchesBinaryTree")
		if(not isinstance(trainSelectMostSimilarBranchThreshold, (int, float)) or isinstance(trainSelectMostSimilarBranchThreshold, bool) or not math.isfinite(trainSelectMostSimilarBranchThreshold)):
			raise RuntimeError("GIAANNcmn_globalDefs error: trainSelectMostSimilarBranchThreshold must be finite and numeric")
		if(trainSelectMostSimilarBranchThreshold < trainSelectMostSimilarBranchMinimumThreshold or trainSelectMostSimilarBranchThreshold > trainSelectMostSimilarBranchMaximumThreshold):
			raise RuntimeError("GIAANNcmn_globalDefs error: trainSelectMostSimilarBranchThreshold must be between 0 and 1 inclusive")
	if(trainVerifyConnectionNonexistentAcrossBranches):
		trainVerifyConnectionNonexistentAcrossBranchesConnectionExistsStrengthThreshold = 0	#mandatory	#minimum preexisting connection strength that prevents training the connection on another branch
		trainVerifyConnectionNonexistentAcrossBranchesMinimumContiguouslyConnectedFinalSegments = 1	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesNoCandidateScore = -1	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesSourceConnectionTensorRank = 5	#mandatory	#properties, branch, segment, target concept, target feature
		trainVerifyConnectionNonexistentAcrossBranchesBucketConnectionTensorRank = 6	#mandatory	#properties, branch, segment, source bucket, target concept, target feature
		trainVerifyConnectionNonexistentAcrossBranchesConnectionPropertyDimension = 0	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesConnectionBranchDimension = 1	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesConnectionSegmentDimension = 2	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesSourceTargetConceptDimension = 3	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesSourceTargetFeatureDimension = 4	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesBucketSourceDimension = 3	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesBucketTargetConceptDimension = 4	#mandatory
		trainVerifyConnectionNonexistentAcrossBranchesBucketTargetFeatureDimension = 5	#mandatory
	if(multipleDendriticBranchesBinaryTree):
		multipleDendriticBranchesBinaryTreeBranchingFactor = 2	#mandatory
		multipleDendriticBranchesBinaryTreeDepthSelectMostConnectedRootBranches = False	#derived var
		multipleDendriticBranchesBinaryTreeDepthSelectMostActivatedRootBranches = False	#derived var
		multipleDendriticBranchesBinaryTreeDepth = numSeedTokensInference	#== arrayNumberOfSegments	#depth of the dendritic binary tree
		if(multipleDendriticBranchesBinaryTreeDepth < 1):
			raise RuntimeError("GIAANNcmn_globalDefs error: multipleDendriticBranchesBinaryTreeDepth must be >= 1")
		if(trainVerifyConnectionNonexistentAcrossBranches):
			multipleDendriticBranchesBinaryTreeDepthSelectMostConnectedRootBranches = True
		if(useTrainDuringInference):
			multipleDendriticBranchesBinaryTreeDepthSelectMostActivatedRootBranches = True
			if(multipleDendriticBranchesBinaryTreeDepthSelectMostActivatedRootBranches):
				if(executionMode=="trainDuringInference" and not inferenceLeakyIntegrateAndFire):
					assert inferenceSegmentTiming=="biased" or inferenceSegmentTiming=="none"	#requires enforceSequentialActivation==False during the inference phase of training
	if(multipleDendriticBranchesRandom):
		if(multipleDendriticBranchesBinaryTree):
			multipleDendriticBranchesNumber = multipleDendriticBranchesBinaryTreeBranchingFactor**(multipleDendriticBranchesBinaryTreeDepth-1)	#note segmentIndex==0 (ie depthIndex==multipleDendriticBranchesBinaryTreeDepth-1) has the most branches, while segmentIndex==numberOfSegments-1 (ie depthIndex==0) has one branch.
		else:
			multipleDendriticBranchesNumber = 5
	else:
		multipleDendriticBranchesNumber = 2	#default: 2	#5, 2	#affects train+inference RAM
else:
	trainSelectMostSimilarBranch = False
	trainVerifyConnectionNonexistentAcrossBranches = False
	multipleDendriticBranchesBinaryTree = False	#mandatory: False when dendritic branches are disabled
	multipleDendriticBranchesNumber = 1
	multipleDendriticBranchesRandom = False
multipleDendriticBranchesIndexLast = multipleDendriticBranchesNumber - 1
if(trainVerifyConnectionNonexistentAcrossBranches):
	trainVerifyConnectionNonexistentAcrossBranchesFractional = True	#default: True	#orig: False	#at most floor(branches/2) owners per source-target-segment connection; reinforce existing owners
	trainVerifyConnectionNonexistentAcrossBranchesCumulative = False	#default: False	#orig: False	#reinforce existing connections and merge target branches joined by a training context
	trainVerifyConnectionNonexistentAcrossBranchesOptimisation1 = True	#default: True	#orig: False	#cache exact ownership indexes and support parallel CPU updates
	trainVerifyConnectionNonexistentAcrossBranchesOptimisation2 = True	#default: True	#orig: False	#indexed per-column connection storage
else:
	trainVerifyConnectionNonexistentAcrossBranchesFractional = False
	trainVerifyConnectionNonexistentAcrossBranchesCumulative = False
	trainVerifyConnectionNonexistentAcrossBranchesOptimisation1 = False
	trainVerifyConnectionNonexistentAcrossBranchesOptimisation2 = False
trainVerifyConnectionNonexistentAcrossBranchesUpgrades = trainVerifyConnectionNonexistentAcrossBranchesFractional or trainVerifyConnectionNonexistentAcrossBranchesCumulative or trainVerifyConnectionNonexistentAcrossBranchesOptimisation1 or trainVerifyConnectionNonexistentAcrossBranchesOptimisation2
if(trainVerifyConnectionNonexistentAcrossBranchesUpgrades):
	branchVerifyZero = 0
	branchVerifyOne = 1
	branchVerifyTwo = 2
	branchVerifyInvalid = -1
	branchVerifySourceRank = 5
	branchVerifyProspectiveRank = 6
	branchVerifyPropertyAxis = 0
	branchVerifyBranchAxis = 1
	branchVerifySegmentAxis = 2
	branchVerifyTargetConceptAxis = 3
	branchVerifyTargetFeatureAxis = 4
	branchVerifyProspectiveBranchAxis = 0
	branchVerifyProspectiveSegmentAxis = 1
	branchVerifyProspectiveSourceConceptAxis = 2
	branchVerifyProspectiveSourceFeatureAxis = 3
	branchVerifyProspectiveTargetConceptAxis = 4
	branchVerifyProspectiveTargetFeatureAxis = 5
	branchVerifyCPU = "cpu"
	branchVerifyRounding = "floor"
	branchVerifyReduction = "amin"
	branchVerifyIndexAttribute = "branchVerifyIndexes"
	branchVerifyCacheVersionIndex = 3
	branchVerifyNeuronAttribute = "featureNeurons"
	branchVerifyInt64Maximum = 9223372036854775807
	branchVerifyInt32Maximum = 2147483647
	branchVerifySchema = 1
	branchVerifyStateFileName = "cumulativeBranches.pt"
	branchVerifySchemaKey = "schema"
	branchVerifyTargetsKey = "targets"
	branchVerifyParentsKey = "parents"
	branchVerifyShapeKey = "shape"
	branchVerifyInvalidInput = "Invalid branch-verification input or inconsistent branch ownership"
	branchVerifyInvalidConfiguration = "Branch verification upgrades require independent random branches, fixed-vocabulary strength-only CPU RAM NLP training, sparse sequence tensors, and no competing router, branch selector, train-during-inference, auxiliary neurons or sequence batching"
	branchVerifyInvalidModel = "Missing or incompatible cumulative branch metadata; use a fresh cumulative training database"
	branchVerifyPackedFileName = "connections.bin"
	branchVerifyPackedFormat = "source-feature-packed-v1"
	branchVerifyPackedMagic = b"GIABR001"
	branchVerifyPackedHeaderFormat = "<8sQQQ32s"
	branchVerifyPackedIndexFields = ("source", "offset", "count", "shape", "digest")
	branchVerifyPackedRecordFields = ("indices", "value")
	branchVerifyPackedInt64 = "<i8"
	branchVerifyPackedInt32 = "<i4"
	branchVerifyPackedFloat32 = "<f4"
	branchVerifyPackedDigestDtype = "V32"
	branchVerifyPackedIndexCacheSize = 256
	branchVerifyPackedReadMode = "rb"
	branchVerifyPackedWriteMode = "w+b"
	branchVerifyTrainingMode = "train"
	branchVerifyPackedTemporaryPrefix = ".connections-"
	branchVerifyPackedInvalid = "Invalid, corrupt, mixed-format or incomplete packed connection storage"
if(trainVerifyConnectionNonexistentAcrossBranchesFractional):
	branchVerifyFractionalBranchDivisor = 2
	branchVerifyFractionalCacheIndex = 4
	branchVerifyFractionalCacheSize = 7
	branchVerifyFractionalInvalidInput = "Fractional branch verification requires valid CPU strength-only float32 sparse updates and in-range connection keys and branches"
	branchVerifyFractionalInvalidConfiguration = "Fractional branch verification requires verification enabled and at least two independent branches; it is incompatible with cumulative verification"
	branchVerifyFractionalExistingOverLimit = "Existing connection exceeds the fractional branch limit; rebuild or supply a compatible checkpoint"
	if(not trainVerifyConnectionNonexistentAcrossBranches or trainVerifyConnectionNonexistentAcrossBranchesCumulative or type(multipleDendriticBranchesNumber) is not int or multipleDendriticBranchesNumber < branchVerifyFractionalBranchDivisor):
		raise ValueError(branchVerifyFractionalInvalidConfiguration)
	branchVerifyFractionalMaximumOwners = multipleDendriticBranchesNumber // branchVerifyFractionalBranchDivisor
if(useContextRoutedBranches):
	multipleDendriticBranchesNumber = contextRoutedBranchesNumber + int(contextRoutedBranchesShared)
	multipleDendriticBranchesIndexLast = multipleDendriticBranchesNumber - contextRoutedBranchesOne
if(useTargetRoutedBranches):
	multipleDendriticBranchesNumber = targetRoutedBranchesNumber
	multipleDendriticBranchesIndexLast = multipleDendriticBranchesNumber - targetRoutedBranchesOne
	multipleDendriticBranchesRandom = False
patchMultipleDendriticBranchesBurstActivationBranch = True
patchMultipleDendriticBranchesSourceActivationBoolean = True
patchMultipleDendriticBranchesOverflowBranch = True


#SANI;
useSANI = True	#default: True	#orig: False	#sequentially activated neuronal input


#Immediate (direct) connections;
enforceDirectConnections = True	#default: True	#orig: False	#prediction requires a direct connection from previous prediction as observed during training (ie adjacent tokens)
if(enforceDirectConnections):
	enforceDirectConnectionsSANI = True	#default: True #orig: False	#enforce activation of first segment (direct feature connection)
	enforceDirectConnectionsIgnoreSeed = True	#default: True #orig: False
else:
	enforceDirectConnectionsSANI = False
	enforceDirectConnectionsIgnoreSeed = False
if(enforceDirectConnectionsSANI):
	useSANI = True	#sequentially activated neuronal input (divide dendrites into segments)	#override
	enforceDirectConnectionsSANIminimal = False	#default: False	#orig: True	#deprecated
else:
	enforceDirectConnectionsSANIminimal = False
minimumPredictionActivationThreshold = 0.0	#explicit threshold application not required (for verification only)
predictionEnsureConnectedToPreviousPrediction = True	#default: True	#ensure every new prediction connects to previous node (requirement is independent of enforceDirectConnections)
predictionEnsureConnectedToPreviousPredictionStrict = True	#default: False #orig: True	#True: predictions must flow from features and column of same name as currently selected token, False: predictions must flow from features of the same name as the currently selected token.


#inference upgrades (nlp dependent only);
if(useDefaultsV2):
	#Calibrated inference and lag-specific input options;
	if(predictionEnsureConnectedToPreviousPredictionStrict==False):
		inferenceUpgradeRerankStrictCandidates = False	#default: False	#orig: False 	#redundant: this functionality is included in inferenceUpgradeCombineNativeAndObservedSourceVotes
		inferenceUpgradeCombineNativeAndObservedSourceVotes = True #default: True	#orig: False #use the same two votes, but allow the other cells representing the last observed token to nominate candidates through their own trained connections. Their candidate can win even when the baseline predicts a different token or abstains.
	else:
		inferenceUpgradeRerankStrictCandidates = True #default: True	#orig: False #rerank the baseline candidates by giving equal weight to its own scores and to evidence from other cells representing the last observed token. Give recently used connections a temporary boost and reduce the influence of unusually strong individual connections. If the baseline has no candidate, it still abstains.
		inferenceUpgradeCombineNativeAndObservedSourceVotes = False

	#Inference graph evidence upgrade;
	inferenceGraphEvidenceUpgrade = False	#default: False	#enable adaptive source evidence sharing; False retains the existing context-likelihood scorer and source behaviour
else:
	inferenceUpgradeRerankStrictCandidates = False
	inferenceUpgradeCombineNativeAndObservedSourceVotes = False
	inferenceGraphEvidenceUpgrade = False
inferenceUpgradeCalibratedVotes = (inferenceUpgradeRerankStrictCandidates or inferenceUpgradeCombineNativeAndObservedSourceVotes) and useBenchmark and useBenchmarkDefaultsEvalTestSetOptim and executionMode == "inference" and useModalityNLP and useDefaultsV2 and inferenceLeakyIntegrateAndFire


#modality global defs;
inferenceInferMissingFeaturesSemanticAdaptiveSupplement = False
if(modalityName=="NLP"):
	from GIAANNnlp_globalDefs import *
elif(modalityName=="OR"):
	from GIAANNor_globalDefs import *
	inferenceUpgradeBindUntrainedSource = False

inferenceUpgradeGradedSoma = True	#default: True	#orig: False	#weight each connected neuron's vote continuously by its positive soma activation
if(inferenceUpgradeBindUntrainedSource and inferenceInferMissingFeatures):
	upgradeConflictingSourceOptions = "inferenceUpgradeBindUntrainedSource and inferenceInferMissingFeatures are mutually exclusive"
	raise RuntimeError(upgradeConflictingSourceOptions)

# Only the explicit benchmark comparison may use semantic donor evidence with the strict reranker.
inferenceStrictMissingFeatureBenchmark = inferenceUpgradeCalibratedVotes and predictionEnsureConnectedToPreviousPredictionStrict and inferenceInferMissingFeatures and inferenceInferMissingFeaturesSemantic
		

#database folder finalise;
if(trainRandomSegmentConnectionLearning and useBenchmark):
	databaseFolderExtension += "-randomSegmentSparsity" + str(float(trainRandomSegmentConnectionLearningSparsity))
databaseFolder = databaseFolderBase + databaseNameBase + databaseFolderExtension + "/"
databaseClearScriptName = "clear.sh"
inferencePromptFile = databaseFolder + inferencePromptFileName
if(modalityName=="NLP"):
	if(useInference):
		if(not useQuickExecution):
			if(datasetType=="textfile"):
				trainPromptFileName = databaseFolder + trainPromptFileName
	posFolder = databaseFolder + posFolder


#Error report;
def printe(str):
	raise RuntimeError(str)


#RAM;
if(useModalityOR):
	useGPUdense = False
	useGPUsparse = False
elif(useModalityNLP):
	if(useAutoresearch):
		useGPUdense = False
		useGPUsparse = False
	else:
		if(useTrainDuringInference):
			useGPUdense = False	#this is a temporary fail-safe mode that allows for seamless transition between per sequence inference and train phase
		else:
			useGPUdense = False	#default: False #orig: True
		if(executionMode=="train"):
			useGPUsparse = False	#default: False	#orig: True		#slight performance increase during train (does not use significant additional GPU ram during train)
		else:
			useGPUsparse = False	#default: False	#orig: True	#inference requires high RAM to store sparse tensors	#inference can be slightly faster CPU sparse tensor operations
useGPUstockSparseTensorDriver = False	#default: False	#orig: False	#opt-in: stock PyTorch CUDA for packed training or device-resident inference
useGPUcustomSparseTensorDriver = False	#default: False	#orig: False	#opt-in: dispatch supported sparse operations to CUDA
useGPUCPUhybridCustomSparseTensorDriver = False		#default: False	#orig: False	#opt-in: use the original adaptive CPU/CUDA sparse driver
if(sum((useGPUstockSparseTensorDriver, useGPUcustomSparseTensorDriver, useGPUCPUhybridCustomSparseTensorDriver)) > 1):
	raise ValueError("Select only one sparse tensor driver")
if(useGPUstockSparseTensorDriver):
	if(not useModalityNLP or executionMode not in ("train", "inference") or inferenceTrainFirstSequences or useTrainDuringInference):
		raise ValueError("The stock CUDA sparse driver supports separate NLP training and inference runs")
	if(not pt.cuda.is_available()):
		raise RuntimeError("The stock CUDA sparse driver requires a visible CUDA device")
	stockSparseCUDADevice = pt.device("cuda")
	useGPUdense = False
	useGPUsparse = executionMode == "inference"
	if(executionMode == "train"):
		stockSparseTileEntries = 1048576
		stockSparseHostName = "giaann_stock_sparse_transport"
		stockSparseHostSource = "GIAANNcmn_stockSparseTrainCommit.cpp"
		stockSparseInvalidBatch = "Stock CUDA training requires packed, fused and deferred sequence batches in CPU RAM"
gpuCustomSparseTensorDriverDisabled = "Enable a custom sparse tensor driver for GPU propagation"
if(useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver):
	gpuCustomSparseTensorDriverMinEntries = 65536
	gpuCustomSparseTensorDriverMaxEntries = (1 << 31)-1
	gpuCustomSparseTensorDriverMaxRank = 64
	gpuCustomSparseTensorDriverMinGatherEntries = 1
	gpuCustomSparseTensorDriverActivationRank = 4
	gpuCustomSparseTensorDriverCUDA = "cuda"
	gpuCustomSparseTensorDriverHistoryRatio = 16
	gpuCustomSparseTensorDriverCommitTileEntries = 1048576
	gpuCustomSparseTensorDriverCompilerFlags = ["-O3", "-fopenmp"]
	gpuCustomSparseTensorDriverLinkerFlags = ["-fopenmp"]
	gpuCustomSparseTensorDriverCommitName = "giaann_gpu_train_commit"
	gpuCustomSparseTensorDriverCommitSource = "GIAANNcmn_gpuTrainCommit.cpp"
	gpuCustomSparseTensorDriverInvalidBlocks = "Expected square CPU FP16/FP32 BSR weights, matching dense state and bias, and a positive number of propagation steps"
	gpuCustomSparseTensorDriverInvalidCoordinates = 1
	gpuCustomSparseTensorDriverMergeTile = 4096
	gpuCustomSparseTensorDriverDeltaRatio = 64
	gpuCustomSparseTensorDriverMaxSegments = 64
	gpuCustomSparseTensorDriverMaxLookupFibers = 512
	gpuCustomSparseTensorDriverPartitionFields = 4
	gpuCustomSparseTensorDriverPackThreads = 8
	gpuCustomSparseTensorDriverDeviceIndex = 0	#logical CUDA device within CUDA_VISIBLE_DEVICES
	gpuCustomSparseTensorDriverLibrary = "libgiaann_coo.so"
	gpuCustomSparseTensorDriverCPU = "cpu"
	gpuCustomSparseTensorDriverVisibleDevices = "CUDA_VISIBLE_DEVICES"
	gpuCustomSparseTensorDriverUnavailable = "GPU custom sparse tensor driver requires a visible CUDA device and a positive COO dispatch threshold"
	gpuCustomSparseTensorDriverBuildError = "Cannot load the GIAANN COO driver. Build it with make -C sparseTensorAccelerator for your GPU."
	gpuCustomSparseTensorDriverInvalidDecay = "Soma decay requires finite non-negative input activation values"
	gpuCustomSparseTensorDriverInvalidKey = "GPU custom sparse tensor driver encountered an out-of-bounds COO coordinate"
	if(gpuCustomSparseTensorDriverDeviceIndex < 0 or not 0 < gpuCustomSparseTensorDriverMinEntries <= gpuCustomSparseTensorDriverMaxEntries or ((useGPUcustomSparseTensorDriver or executionMode != "train") and (not pt.cuda.is_available() or gpuCustomSparseTensorDriverDeviceIndex >= pt.cuda.device_count()))):
		raise RuntimeError(gpuCustomSparseTensorDriverUnavailable)
useGPUsparseStrict = True	#default: True	#orig: False	#optional	#enforce strict sparse device during transfer to/from dense tensors (make conversion process always use sparse device)	 #no significant difference in speed; can theoretically affect peak CPU or GPU RAM
useGPUfileio = False	#default: False	#orig: useGPUsparse

if(useGPUsparse):
	trainSparseConnectionsTensor = False	#default: False	#orig: False
	trainSparseNeuronsTensor = False	#default: False	#orig: False
else:
	trainSparseConnectionsTensor = True	#default: True	#orig: True	#use sparse connections tensor during training of sequence
	trainSparseNeuronsTensor = True		#default: True	#orig: True	#use sparse neurons tensor during training of sequence
if(trainSparseNeuronsTensor):
	assert trainSparseConnectionsTensor, "trainSparseNeuronsTensor requires trainSparseConnectionsTensor=True"
trainConnectionsAllowSelfTransitions = False	#default: False	#allow same-column/feature transitions required when repeated occurrences share one neuron

if((executionMode=="train" or executionMode=="trainAndInference") and not useDrawNetworkIndependently):
	storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam = True	#default: False	#orig2: True	#train is faster with True	#orig1: False	#required to be False for high database sizes > ~1M training sequences	#store database feature connections and column separated feature neuron data in RAM, else dynamically load these from filesystem per sequence
else:
	storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam = False	#default: False		#optional	#inference is faster with False
if(storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
	useGPUdatabase = False	#default: False	#default: False
	resizeTensorsOnRAMdatabaseSave = False	#default: False #orig: True	#resize all feature neuron and connections tensors during final RAM database save
	resizeTensorsOnRAMdatabaseLoad = False	#default: False #orig: True	#resize all feature neuron and connections tensors during initial RAM database load

databaseWriteProgressivelyReleaseConnectionTensors = True	#release connection tensors after each successful final training column save; retain neurons and global metadata
databaseWriteReleasedConnectionTensorsError = "Connection tensors were released after the final training save; reload the database before accessing or saving connections again"
databaseWriteReleaseConnectionTensorsInvalidState = "Progressive connection release requires an unreleased RAM-resident training column"

if(executionMode=="train" or executionMode=="trainAndInference"):
	storeDatabaseGlobalFeatureNeuronsInRam = False		 #default: False	#orig: True		#optional	#if storeDatabaseGlobalFeatureNeuronsInRam=False use feature neuron tensors in observed columns (note feature connection tensors are always in observed columns)	#inferenceMode=True always overrides with storeDatabaseGlobalFeatureNeuronsInRam=True	
else:
	storeDatabaseGlobalFeatureNeuronsInRam = True		#mandatory: True	#if storeDatabaseGlobalFeatureNeuronsInRam=True use global feature neuron tensors	#inferenceMode=True always overrides with storeDatabaseGlobalFeatureNeuronsInRam=True
trainEndGenerateGlobalFeatureNeuronsTensor = False	#derived var
inferenceStartGenerateGlobalFeatureNeuronsTensor = False	#derived var
if(not storeDatabaseGlobalFeatureNeuronsInRam):
	if(executionMode=="train"):
		trainEndGenerateGlobalFeatureNeuronsTensor = False	#default: False	#orig: False	#generates and saves a globalFeatureNeurons at the end of training (not just individual column featureNeurons tensors)
	elif(executionMode=="inference"):
		inferenceStartGenerateGlobalFeatureNeuronsTensor = False	#default: False	#orig: False	#generates and saves a globalFeatureNeurons at the start of inference after being trained with storeDatabaseGlobalFeatureNeuronsInRam=False (with individual column featureNeurons tensors)


#Inference segment activation times;
if(useInference):
	if(inferenceLeakyIntegrateAndFire):
		inferenceUseNeuronFeaturePropertiesTime = False	#mandatory: False; dendritic propagation explicitly represents signal timing
		inferenceUseNeuronFeaturePropertiesTimeExact = False	#mandatory: False; dendritic propagation explicitly represents signal timing
	else:
		if(inferenceSegmentTiming=="none"):
			inferenceUseNeuronFeaturePropertiesTime = False
			inferenceUseNeuronFeaturePropertiesTimeExact = False
		elif(inferenceSegmentTiming=="biased"):
			inferenceUseNeuronFeaturePropertiesTime = True
			inferenceUseNeuronFeaturePropertiesTimeExact = False	
		elif(inferenceSegmentTiming=="exact"):
			inferenceUseNeuronFeaturePropertiesTime = True
			inferenceUseNeuronFeaturePropertiesTimeExact = True
		elif(inferenceSegmentTiming=="seq"):
			inferenceUseNeuronFeaturePropertiesTime = False	#seq applies sequentiality checks only, without timing bias
			inferenceUseNeuronFeaturePropertiesTimeExact = False
		else:
			printe("inferenceSegmentTiming error")


#Array properties (disable to optimise train speed/RAM during train);
arrayIndexPropertiesEfficient = True	#default: True	#orig: False (required for drawing pos types)
if(arrayIndexPropertiesEfficient):
	arrayIndexPropertiesStrength = True
	arrayIndexPropertiesPermanence = False
	arrayIndexPropertiesActivation = False	#inference only (see arrayIndexPropertiesActivationCreate)
	arrayIndexPropertiesTime = False	#inference only (see arrayIndexPropertiesTimeCreate)
	arrayIndexPropertiesPos = False
else:
	arrayIndexPropertiesStrength = True	#default: True
	arrayIndexPropertiesPermanence = True	#default: True
	arrayIndexPropertiesActivation = False	#default: False	#inference only (see arrayIndexPropertiesActivationCreate)
	arrayIndexPropertiesTime = False 	#default: False	#inference only (see arrayIndexPropertiesTimeCreate)
	arrayIndexPropertiesPos = True	#default: True
if(trainSelectMostSimilarBranch):
	if(not arrayIndexPropertiesStrength):
		raise RuntimeError("GIAANNcmn_globalDefs error: trainSelectMostSimilarBranch requires arrayIndexPropertiesStrength")
arrayIndexPropertiesActivationCreateInference = arrayIndexPropertiesActivation or True
arrayIndexPropertiesTimeCreateInference = arrayIndexPropertiesTime or inferenceUseNeuronFeaturePropertiesTime


#inference upgrades;
if(useDefaultsV2):
	if(predictionEnsureConnectedToPreviousPredictionStrict==False):
		inferenceUpgradeObservedSourcesOnAbstention = False	#default: False #orig: False	#keep every prediction the baseline makes. When it cannot predict, use the most likely next token from the observed-source cells.
		if(inferenceUpgradeCombineNativeAndObservedSourceVotes==False and inferenceUpgradeRerankStrictCandidates==False):
			inferenceUpgradeFacilitateRecentSynapsesAndFillAbstentions = True	#default: True #orig: False 	#when the baseline can predict, give extra weight to existing synapses recently traversed in the same excerpt. When it abstains, use observed-source inference.
		else:
			inferenceUpgradeFacilitateRecentSynapsesAndFillAbstentions = False	#no benefit
		inferenceUpgradeAdaptLocalAndObservedSourceWeights = False	#default: False #orig: False	#combine the baseline and observed-source predictions, giving more weight to whichever has been more accurate earlier in the excerpt. Also give a temporary boost to recently used connections.
	else:
		inferenceUpgradeObservedSourcesOnAbstention = False
		inferenceUpgradeFacilitateRecentSynapsesAndFillAbstentions = False
		inferenceUpgradeAdaptLocalAndObservedSourceWeights = False
	inferenceUpgradePrefixOnlyEvaluation = False	#default: False #orig: False- assign each token to a concept column using only the text available when the prediction is due. The historical evaluator can change its prediction when a noun after the target changed.
	if(inferenceUpgradePrefixOnlyEvaluation):
		trainUpgradeWithObservableNounAnchors = True	#default: True #orig: False	 #train and evaluate with the same rule for starting a concept column, using noun information available as each token arrives.
		if(predictionEnsureConnectedToPreviousPrediction==False):
			inferenceUpgradeLearnSharedInputDendriticBranches = True	#default: True #orig: False	 #train branches to respond when the two preceding observed tokens activate inputs to the same branch, then combine that evidence with the baseline prediction. Allowing those inputs to meet anywhere on the same target cell.
		else:
			inferenceUpgradeLearnSharedInputDendriticBranches = False
		if(predictionEnsureConnectedToPreviousPredictionStrict==False):
			inferenceUpgradeObservedSourceInference = True	#default: True #orig: False	#keep up to 64 plausible source cells and combines the next-token evidence from their trained outgoing connections. The baseline assigns the last observed token to one source cell.
			inferenceUpgradeApplyBranchEvidenceByCandidateToken = True	#default: True #orig: False	 #sum learned branch evidence across cells predicting the same token and uses that sum to increase the token score.
		else:
			inferenceUpgradeObservedSourceInference = False
			inferenceUpgradeApplyBranchEvidenceByCandidateToken = False

		trainUpgradeLearnEightLagInputs = False #default: False	#orig: False	#during training, each target cell learns which tokens send it input at each of the eight preceding positions. During inference, a cell needs a learned connection from the latest token and gains support when earlier tokens also match their learned positions.
		if(predictionEnsureConnectedToPreviousPrediction==False):
			inferenceUpgradeApplyBranchVoteOnce = False #default: False	#orig: False	#apply the learned branch evidence once when combining it with the other prediction scores. The current code counts that evidence twice when both branch-mixing paths are active.
		else:
			inferenceUpgradeApplyBranchVoteOnce = False
		# Both votes use the selected native source for the local half of the competition.
	else:
		inferenceUpgradeObservedSourceInference = False
		trainUpgradeWithObservableNounAnchors = False
		inferenceUpgradeLearnSharedInputDendriticBranches = False
		inferenceUpgradeApplyBranchEvidenceByCandidateToken = False
		
		trainUpgradeLearnEightLagInputs = False
		inferenceUpgradeApplyBranchVoteOnce = False
else:
	inferenceUpgradeObservedSourcesOnAbstention = False
	inferenceUpgradeFacilitateRecentSynapsesAndFillAbstentions = False
	inferenceUpgradeAdaptLocalAndObservedSourceWeights = False
	inferenceUpgradePrefixOnlyEvaluation = False
	inferenceUpgradeObservedSourceInference = False
	trainUpgradeWithObservableNounAnchors = False
	inferenceUpgradeLearnSharedInputDendriticBranches = False
	inferenceUpgradeApplyBranchEvidenceByCandidateToken = False
	
	trainUpgradeLearnEightLagInputs = False
	inferenceUpgradeApplyBranchVoteOnce = False

inferenceUpgradeObservedSources = inferenceUpgradeCalibratedVotes or inferenceUpgradeObservedSourcesOnAbstention or inferenceUpgradeFacilitateRecentSynapsesAndFillAbstentions or inferenceUpgradeAdaptLocalAndObservedSourceWeights or inferenceUpgradeObservedSourceInference or inferenceUpgradeApplyBranchEvidenceByCandidateToken
inferenceUpgradeReadout = inferenceUpgradeObservedSources or inferenceUpgradeLearnSharedInputDendriticBranches or trainUpgradeLearnEightLagInputs
inferenceUpgradeBranchBank = inferenceUpgradeLearnSharedInputDendriticBranches or inferenceUpgradeApplyBranchEvidenceByCandidateToken
if(inferenceUpgradeReadout or inferenceUpgradePrefixOnlyEvaluation or trainUpgradeWithObservableNounAnchors):
	"""Parameters of the observed-source, causal routing and shared-input branch upgrades."""

	upgradeZero = 0
	upgradeOne = 1
	upgradeTwo = 2
	upgradeAbsent = -1
	upgradeSourceWidth = 64
	upgradeTraceWindow = 128
	upgradeTraceStrength = 0.25
	upgradeAdvantageDecay = 0.97
	upgradeAdvantageScale = 2.0
	upgradeAdvantageLimit = 6.0
	upgradeBranchCount = 4
	upgradeBranchSlots = 4
	upgradeBranchAfferentCache = 128
	upgradeBranchRecruitment = 8
	upgradeBranchQueryBatch = 512
	upgradeBranchReadExposures = "SELECT target,count FROM exposures WHERE target IN ({})"
	upgradeBranchReadContacts = "SELECT target,branch,compartment,source,weight FROM contacts WHERE target IN ({})"
	upgradeBranchAddExposures = "INSERT INTO exposures VALUES(?,?) ON CONFLICT(target) DO UPDATE SET count=count+excluded.count"
	upgradeBranchAddContacts = "INSERT INTO contacts VALUES(?,?,?,?,?) ON CONFLICT(target,branch,compartment,source) DO UPDATE SET weight=weight+excluded.weight"
	upgradeProximal = 0
	upgradeDistal = 1
	upgradeBranchHalf = 0.5
	upgradeBranchSmoothing = 8.0
	upgradeBranchGainCap = 3.0
	upgradeBranchStorageName = "sharedInputDendriticBranches.sqlite3"
	upgradeBranchStorageVersion = 1
	upgradeUTF8 = "utf-8"
	upgradeNeutralPOS = "X"
	upgradeInvalidConfiguration = "Prediction upgrades require the fixed aligned subword vocabulary and a single-branch native likelihood readout."
	upgradeInvalidSource = "Prediction upgrade received an invalid physical source, candidate, or sequence position."
	upgradeInvalidScores = "Prediction upgrade received invalid native or distributed candidate weights."
	upgradeInvalidBranchStore = "Shared-input dendritic checkpoint is missing or incompatible. Train with inferenceUpgradeLearnSharedInputDendriticBranches enabled before scoring with branch evidence."
	upgradeReadoutAttribute = "upgradeReadout"
	upgradePooledCandidatesAttribute = "upgradePooledCandidates"
	upgradePooledCandidatesCache = 128
	upgradeNoContinuation = "No trained local, observed-source or branch evidence for this prediction"
	upgradeInvalidPrefixConfiguration = "Prefix-only evaluation requires teacher-forced native subword likelihood inference, a nonempty seed and fixed first-noun columns."

	# Fixed-lag source smoothing and competition between native and observed-source votes.
	upgradeSourceHistoryLags = 4
	upgradeRetainedSources = 8
	upgradeTransmittingSources = 4
	upgradeReversePoolWeight = 0.1
	upgradeCalibratedVoteWeight = 0.5
	upgradeImmediateStrengthExponent = 0.5
	upgradeDelayedEvidenceGain = 2.0
	upgradeCalibratedTokenLimit = 48
	upgradeSourceFrameCacheSize = 128
	upgradeStableSort = "stable"

	# Afferents use a subword, a lag compartment and a physical postsynaptic cell.
	upgradeInputLags = 8
	upgradeInputMinimumCount = 2
	upgradeInputProposals = 256
	upgradeInputTokenLimit = 12
	upgradeInputVoteWeight = 0.125
	upgradeInputPrior = 0.5
	upgradeInputSupport = 16.0
	upgradeInputEvidenceExponent = 0.5
	upgradeInputRowCache = 128
	upgradeInputStorageName = "eightLagInputs.sqlite3"
	upgradeInputStorageVersion = 1
	upgradeInputPackedDirectory = None	# Optional read-only packed physical afferents from the matching training run.
	upgradeInputInvalidStore = "Eight-lag input checkpoint is missing or incompatible with the network and its training ownership."
	upgradeInputInvalidHistory = "Eight-lag input scoring requires one to eight valid observed subwords from the current sequence."
	upgradeInputMemoryDatabase = ":memory:"
	upgradeInputReadOnly = "?mode=ro"
	upgradeInputReadWrite = "?mode=rw"
	upgradeInputMetadataSchema = "CREATE TABLE metadata(version INTEGER, columns INTEGER, features INTEGER, lags INTEGER, observableAnchors INTEGER)"
	upgradeInputInsertMetadata = "INSERT INTO metadata VALUES(?,?,?,?,?)"
	upgradeInputReadMetadata = "SELECT * FROM metadata"
	upgradeInputCellsSchema = "CREATE TABLE cells(target INTEGER PRIMARY KEY, count INTEGER NOT NULL)"
	upgradeInputWordsSchema = "CREATE TABLE words(source INTEGER PRIMARY KEY, count INTEGER NOT NULL)"
	upgradeInputContactsSchema = "CREATE TABLE contacts(lag INTEGER, source INTEGER, target INTEGER, count INTEGER NOT NULL, PRIMARY KEY(lag,source,target)) WITHOUT ROWID"
	upgradeInputAddCell = "INSERT INTO cells VALUES(?,?) ON CONFLICT(target) DO UPDATE SET count=count+excluded.count"
	upgradeInputAddWord = "INSERT INTO words VALUES(?,?) ON CONFLICT(source) DO UPDATE SET count=count+excluded.count"
	upgradeInputAddContact = "INSERT INTO contacts VALUES(?,?,?,?) ON CONFLICT(lag,source,target) DO UPDATE SET count=count+excluded.count"
	upgradeInputReadWords = "SELECT source,count FROM words ORDER BY source"
	upgradeInputReadRow = "SELECT target,count FROM contacts WHERE lag=? AND source=? AND count>=? ORDER BY target"
	upgradeInputReadCells = "SELECT target,count FROM cells WHERE target IN ({}) ORDER BY target"
	upgradeInputQueryBatch = 512
	upgradeInputBegin = "BEGIN"
	upgradeInputSavepoint = "SAVEPOINT eight_lag_sequence"
	upgradeInputRollback = "ROLLBACK TO eight_lag_sequence"
	upgradeInputRelease = "RELEASE eight_lag_sequence"
	upgradeInputReadyFile = "ready.json"
	upgradeInputFrequenciesFile = "lexical_frequencies.npy"
	upgradeInputCellsFile = "cells.bin"
	upgradeInputPackedEvents = "events"
	upgradeInputPackedTargets = "targets"
	upgradeInputPackedLags = "lags"
	upgradeInputCellAddress = "address"
	upgradeInputCellCount = "count"
	upgradeInputUInt64 = "<u8"
	upgradeInputUInt32 = "<u4"
	upgradeInputReadMode = "r"
	upgradeInputLagFile = "lag{}"
	upgradeInputRowSuffix = ".rows"
	upgradeInputContactsSuffix = ".bin"
	upgradeCalibratedSourceFrameAttribute = "calibratedSourceFrame"
	upgradeInputSQLSeparator = ","
	upgradeInputSQLParameter = "?"
	upgradeInputTrainingFile = "training.json"
	upgradeInputPackedSequenceCount = "count"
	upgradeInputPackedObservations = "observations"
	upgradeInputPackedOwnership = "observableAnchors"
	upgradeInputRankOffsetsSuffix = ".prows"
	upgradeInputNomineesSuffix = ".ptop"



#Beam search;
if(useInference):
	inferenceBeamSearch = False	#default: False	#orig: False
	if(inferenceBeamSearch):
		inferenceBeamSearchObservedSources = False	#experimental: infer the latent source cell after observing its subword
		if(inferenceBeamSearchObservedSources):
			inferenceBeamSearchObservedSourceInvalidConfiguration = "Observed-source search requires frozen, single-branch, teacher-forced subword likelihood beam inference"
	else:
		inferenceBeamSearchObservedSources = False
	inferenceBeamSearchLikelihood = inferenceBeamSearch and useDefaultsV2 and useModalityNLP and inferenceLeakyIntegrateAndFire
	inferenceBeamScoreStrategy = "nodeActivation"	#options: "nodeActivation", "activation_connection", "connection"
	inferenceBeamConceptColumnNodeActivationThreshold = 0.0
	inferenceBeamInstanceNodeActivationThreshold = 0.0
	inferenceBeamInstancePreferActiveNodeCounts = False		  #optional: prioritise columns with more active nodes (count-based)
	inferenceBeamInstancePreferInternalConnectivity = False      #optional: prioritise columns with stronger internal connectivity between active nodes
	inferenceBeamInstancePreferAdjacentOverlap = False           #optional: prioritise columns sharing active features with adjacent columns
	inferenceBeamWidth = 3	#default: 3	#orig: 3
	inferenceBeamDepth = 6	#default: 3	#orig: 6
	if(inferenceBeamSearchLikelihood or inferenceUpgradeObservedSources):
		inferenceBeamSearchZero = 0
		inferenceBeamSearchOne = 1
		inferenceBeamSearchTwo = 2
		inferenceBeamSearchMaximumWidth = 64
		inferenceBeamSearchInvalidParameter = "Likelihood beam search parameter is outside its supported range"
		inferenceBeamSearchInvalidState = "Likelihood beam search received inconsistent state or candidates"
	if(inferenceBeamSearchObservedSources or inferenceUpgradeObservedSources):
		inferenceBeamSearchObservedSourcePoolWeight = 0.75
		inferenceBeamSearchObservedSourcePriorWeight = 0.01
		inferenceBeamSearchObservedSourceIndexDirectory = None	#None reads the frozen native checkpoint directly
		inferenceBeamSearchObservedSourceRowCache = 2048
		inferenceBeamSearchObservedSourcePoolCache = 128
		inferenceBeamSearchObservedSourceIndexVersion = 1
		inferenceBeamSearchObservedSourceIndexFile = "manifest.json"
		inferenceBeamSearchObservedSourceArraySuffix = ".npy"
		inferenceBeamSearchObservedSourceMapMode = "r"
		inferenceBeamSearchObservedSourceSort = "stable"
		inferenceBeamSearchObservedSourceArrays = ("keys", "counts", "lex", "rows", "targets", "strengths", "pooledRows", "pooledTargets", "pooledStrengths")
		inferenceBeamSearchObservedSourceManifestKeys = ("version", "database", "concepts", "features", "segment", "vocabulary")
		inferenceBeamSearchObservedSourceInvalidIndex = "Observed-source index does not match the frozen checkpoint"
		inferenceBeamSearchObservedSourceIndexAttribute = "observedSourceIndex"
	if(inferenceBeamSearchLikelihood):
		inferenceBeamSearchLikelihoodStrategy = "contextLikelihood"
		inferenceBeamScoreStrategy = inferenceBeamSearchLikelihoodStrategy
		inferenceBeamWidth = 2
		inferenceBeamDepth = 2
		inferenceBeamSearchAdmitSubthreshold = True
		inferenceBeamSearchMinimumActivationRatio = 0.0
		inferenceBeamSearchExtraCandidates = 256
		inferenceBeamSearchContinuationWeight = 0.15
		inferenceBeamSearchSubthresholdPenalty = 0.75
		inferenceBeamSearchPreserveEligibleScores = False
		inferenceBeamSearchLimitRootGap = True
		inferenceBeamSearchMaximumRootLogGap = 0.1
		inferenceBeamSearchRecordDiagnostics = False
		inferenceBeamSearchDiagnosticMaximumWeight = 1.0
		inferenceBeamSearchPruneDominated = True
		inferenceBeamSearchProjectTerminalState = True
		inferenceBeamSearchThree = 3
		inferenceBeamSearchMaximumDepth = 8
		inferenceBeamSearchMaximumExtraCandidates = 1024
		inferenceBeamSearchContinuationFloor = 1e-12
		inferenceBeamSearchMinimumScore = -1e30	#finite sentinel keeps native chunk settings serialisable; below every representable candidate log score
		inferenceBeamSearchFeaturesKey = "features"
		inferenceBeamSearchTimeKey = "time"
		inferenceBeamSearchArrivalKey = "somaActivationFromLastSegmentKeys"
		inferenceBeamSearchColumnKey = "selectedColumnIndex"
		inferenceBeamSearchDeactivatedKey = "deactivatedNeurons"
		inferenceBeamSearchContextAttributes = ("contextLikelihoodHistory", "contextLikelihoodColumnOrigins", "contextLikelihoodPosition", "columnLikelihoodHistory", "columnLikelihoodColumn", "columnLikelihoodEpoch", "columnLikelihoodPosition", "columnLikelihoodRecordedPosition")
		inferenceBeamSearchConfigurationNames = ("inferenceBeamSearchLikelihood", "inferenceBeamScoreStrategy", "inferenceBeamWidth", "inferenceBeamDepth", "inferenceBeamSearchAdmitSubthreshold", "inferenceBeamSearchMinimumActivationRatio", "inferenceBeamSearchExtraCandidates", "inferenceBeamSearchContinuationWeight", "inferenceBeamSearchSubthresholdPenalty", "inferenceBeamSearchPreserveEligibleScores", "inferenceBeamSearchLimitRootGap", "inferenceBeamSearchMaximumRootLogGap", "inferenceBeamSearchPruneDominated", "inferenceBeamSearchProjectTerminalState", "inferenceBeamSearchRecordDiagnostics", "inferenceBeamSearchDiagnosticMaximumWeight")
		inferenceBeamSearchConfigurationLabelSuffix = ":"
		inferenceBeamSearchInvalidConfiguration = "Likelihood beam search requires static CPU single-branch NLP LIF with strict direct connections, context and column likelihood, token aggregation, no auxiliary sources or time properties"
		inferenceBeamSearchNoCandidates = "Likelihood beam search has no eligible source-connected candidates"
		if(inferenceBeamSearchObservedSources):
			inferenceBeamDepth = inferenceBeamSearchOne	#posterior predictive next-token decision
			inferenceBeamSearchObservedSourceContext = True	#apply the existing dendritic likelihood to the latent-source predictive distribution
			inferenceBeamWidth = 64
			inferenceBeamSearchConfigurationNames += ("inferenceBeamSearchObservedSources", "inferenceBeamSearchObservedSourceContext", "inferenceBeamSearchObservedSourcePoolWeight", "inferenceBeamSearchObservedSourcePriorWeight", "inferenceBeamSearchObservedSourceIndexDirectory")

	#optimisations;
	inferenceStrengthLookupCache = True	#default: True	#orig: False	#cache strength lookup during inference
	if(inferenceBeamSearch):
		inferenceStrengthLookupBypass = False	#mandatory: False
	else:
		inferenceStrengthLookupBypass = True	#default: True	#bypass cache strength lookup during inference
	if(inferenceStrengthLookupBypass):
		assert not inferenceBeamSearch, "beamSearchSelectSingleStepFeature: inferenceStrengthLookupBypass requires inferenceBeamSearch=False"
		assert inferenceBeamScoreStrategy == "nodeActivation", "beamSearchSelectSingleStepFeature: inferenceStrengthLookupBypass requires inferenceBeamScoreStrategy='nodeActivation'"
		assert not inferenceBeamInstancePreferInternalConnectivity, "beamSearchSelectSingleStepFeature: inferenceStrengthLookupBypass requires connectivity inferenceBeamInstancePreferInternalConnectivity disabled"
		assert not inferenceBeamInstancePreferAdjacentOverlap, "beamSearchSelectSingleStepFeature: inferenceStrengthLookupBypass requires connectivity inferenceBeamInstancePreferAdjacentOverlap disabled"


#Inference activations;
if(useInference):
	if(inferenceLeakyIntegrateAndFire):
		inferenceActivationFunction = True	#default:True
	else:
		if(useBenchmarkDefaultsEvalTestSetOptim):
			inferenceActivationFunction = False	#default:False	
		else:
			inferenceActivationFunction = True	#default:True	#orig:False	#required to prevent exponential runaway of activations (that negatively affects predictionNetwork loss optimisation)
	if(trainDendriticBranchesPredictionErrorCorrection):
		inferenceActivationFunction = False	#learn the linear LIF branch response using bounded margin steps
	if(useSANI):
		inferenceApplySequentialActivationSparse = True	#default: True	#orig: False
		if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or trainDendriticBranchesPredictionErrorCorrection):
			inferenceConnectionsStrengthBoolean = False	#default: False #orig: True
		else:		
			if(useBenchmarkDefaultsEvalTestSetOptim):
				inferenceConnectionsStrengthBoolean = False		#False: with inferenceActivationsType = "boolf" this typically provides lower train-set accuracy, higher test-set accuracy	#do not overweight by common features (e.g. determiners)
			else:
				inferenceConnectionsStrengthBoolean = True	#default: True #orig: True
		inferenceSourceActivationsBoolean = True	#default: True (do not sum SANI segments)	#orig: False
	else:
		inferenceConnectionsStrengthBoolean = False	#default: False	
		inferenceSourceActivationsBoolean = True	#default: True	#orig: False (theoretically effectively True)
	if(inferenceLeakyIntegrateAndFire):
		inferenceSegmentActivationsBoolean = False	#mandatory: False; segment and soma activation levels must remain continuous
	else:
		if(useSANI):
			if(inferenceActivationsType == "intf+c"):
				inferenceSegmentActivationsBoolean = False
			elif(inferenceActivationsType == "boolf"):
				inferenceSegmentActivationsBoolean = True
				inferenceSegmentActivationsBooleanFeatureSegmentsOnly = True
			elif(inferenceActivationsType == "boolf+c"):
				inferenceSegmentActivationsBoolean = True
				inferenceSegmentActivationsBooleanFeatureSegmentsOnly = False
			else:
				printe("inferenceActivationsType error")
		else:
			inferenceSegmentActivationsBoolean = False	#default: False	
	inferenceSeedNetwork = True	#default: True
		

#Inference optimisations;
inferenceOnlyRetainPredictedTargetObservedColumn = False	#default: False	#orig: False	#load/evict one observed column per prediction step	#the majority of inference memory is the sparse global activation tensors (not the observed column connections)
inferenceOnlyRetainPredictedTargetObservedColumnBeamSearch = False	#default: False	#orig: False	#True: retain only current beam-search target(s); False: retain all beam-search targets	#the majority of inference memory is the sparse global activation tensors (not the observed column connections)
if(useDefaultsV2):
	optimiseInferenceCPUthreads = False	#default: False	#orig: False	#limit CPU intra-op threading during each inference sequence; restore the caller's thread count afterwards
	if(optimiseInferenceCPUthreads):
		inferenceCPUthreads = 8	#CPU intra-op thread ceiling for long-context inference; preserve any lower caller limit
		inferenceCPUthreadsMinimum = 1
		inferenceCPUthreadsInvalid = "inferenceCPUthreads must be a positive integer"
	optimiseInferenceSparseSomaDecay = True	#default: True	#orig: False	#preserve sorted sparse coordinates during soma decay instead of sorting the entire activation state twice
	if(inferenceLeakyIntegrateAndFire and not multipleDendriticBranchesBinaryTree):
		optimiseInferenceCandidateLookup = True	#default: True	#orig: False	#score only eligible neurons' soma and terminal-column signals; retain the complete live activation state
		optimiseInferenceSparsePropagation = True	#default: True	#orig: False	#copy stationary column ranges and merge only moving feature segments with the soma instead of sorting the complete state
		optimiseInferenceSparseColumnAdvance = False	#default: False	#orig: False	#advance ordered column ranges and merge only terminal-column collisions; measured column savings have not established a consistent total inference speedup
		if(optimiseInferenceCandidateLookup):
			inferenceCandidateLookupZero = 0
			inferenceCandidateLookupStep = 1
			inferenceCandidateLookupVectorDimension = 0
			inferenceCandidateLookupEntryDimension = 1
			inferenceCandidateLookupRoundingMode = "floor"
			inferenceCandidateLookupRequiredCondition = "enforceLastSegmentMustBeActive"
			inferenceCandidateLookupInvalidConfiguration = "Candidate activation lookup requires non-tree LIF inference with last-segment eligibility"
			inferenceCandidateLookupInvalidState = "Candidate activation lookup requires a finite non-negative sparse COO activation state with valid LIF dimensions and coordinates"
			inferenceCandidateLookupInvalidKeys = "Candidate activation lookup requires sorted in-range int64 eligibility keys on the activation device"
			inferenceCandidateLookupKeyOverflow = "Candidate activation lookup coordinates exceed the int64 key range"
		if(optimiseInferenceSparsePropagation):
			inferenceSparsePropagationStep = 1
			inferenceSparsePropagationEntryDimension = 1
			inferenceSparsePropagationVectorDimension = 0
			inferenceSparsePropagationInvalidState = "Ordered propagation requires enabled non-tree LIF inference and a coalesced activation state with valid segment dimensions"
		inferenceSparseColumnAdvanceInvalidState = "Ordered column advancement requires enabled non-tree LIF column segments and a valid coalesced sparse activation state"
		if(optimiseInferenceSparseColumnAdvance):
			inferenceSparseColumnAdvanceStep = 1
			inferenceSparseColumnAdvanceUnit = 1.0
			inferenceSparseColumnAdvanceZero = 0.0
			inferenceSparseColumnAdvanceEntryDimension = 1
			inferenceSparseColumnAdvanceVectorDimension = 0
			inferenceSparseColumnAdvanceInvalidDecay = "Ordered column advancement requires a finite last-column decay rate within [0, 1]"
			inferenceSparseColumnAdvanceOptionName = "optimiseInferenceSparseColumnAdvance:"
	else:
		optimiseInferenceCandidateLookup = False
		optimiseInferenceSparsePropagation = False
		optimiseInferenceSparseColumnAdvance = False
	if(inferenceLeakyIntegrateAndFire and not useGPUdense and not useGPUsparse):
		optimiseInferenceSparseBurst = True	#default: True	#orig: False	#locate and update one burst coordinate without a full-state sparse merge
	else:
		optimiseInferenceSparseBurst = False
	inferenceSparseBurstInvalidState = "Sparse burst lookup requires enabled LIF inference and a floating-point rank-four CPU sparse COO activation state"
	if(optimiseInferenceSparseBurst):
		inferenceSparseBurstZero = 0
		inferenceSparseBurstSingleEntry = 1
		inferenceSparseBurstEntryDimension = 1
		inferenceSparseBurstVectorDimension = 0
		inferenceSparseBurstDeviceType = "cpu"
		inferenceSparseBurstInvalidUpdate = "Sparse burst lookup requires one finite non-negative activation and one valid int64 coordinate on the activation device"
else:
	optimiseInferenceCPUthreads = False
	optimiseInferenceSparseSomaDecay = False
	optimiseInferenceCandidateLookup = False
	optimiseInferenceSparsePropagation = False
	optimiseInferenceSparseColumnAdvance = False
	optimiseInferenceSparseBurst = False


#Train optimisations;
trainSequenceObservedColumnsUseSequenceFeaturesOnly = True	#default:True	#optional	#sequence observed columns arrays only store sequence features.	#will affect which network changes can be visualised
#trainSequenceObservedColumnsUseSequenceFeaturesOnly can be upgraded so only a limited amount of data is ever loaded to GPU during train (it currently temporarily masks entire feature arrays in GPU during transfer phase)
trainSequenceObservedColumnsMatchSequenceWords = True	#mantatory		#introduced GIAANNproto1b12a; more robust method for training (independently train each instance of a concept in a sequence)	#False: not robust as there may be less concept columns than concepts referenced in sequence (if multiple references to the same column)	
optimisationCombineSparseUpdatesPerSequence = True	#default: True	#orig: False	#updateObservedColumnsEfficient combines sparse updates per sequence instead of per column (reduces calls to coalesce) 
optimisationUseCUDAObservedColumnUpdateKernel = False	#default: False	#use custom CUDA sparse accumulator for updateObservedColumnsEfficient strength updates
if(optimisationUseCUDAObservedColumnUpdateKernel):
	assert useGPUsparse, "optimisationUseCUDAObservedColumnUpdateKernel requires useGPUsparse=True"
	assert useGPUsparseStrict, "optimisationUseCUDAObservedColumnUpdateKernel requires useGPUsparseStrict=True"
optimisationGetTrainRequiredSourceFeatureIndicesByObservedColumnVectorize = True	#default: True	#orig: False	#vectorise exact per-column source-feature detection for trainSequenceObservedColumnsUseSequenceFeaturesOnly/trainSequenceObservedColumnsMatchSequenceWords
optimisationGetFeatureConnectionsForSourceFeatureCache = False 	#default: not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam	#orig: False	#cache stored source-feature file indices per observed column to avoid repeated directory scans when storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam=False
optimisationNormaliseSourceFeatureIndicesDisabled = False	#default: False	#orig: False
optimisationObservedColumnsWriteMetadataCheck = False	#default: False, orig: False
optimisationArrayIndexPropertiesEfficientSerialConnections = False	#default: False #orig: True	#uses less GPU RAM
optimisationArrayIndexPropertiesEfficientSerialNeurons = False	#default: False #orig: False
if(useBenchmark and executionMode == "train" and trainMaxSequences == 100000 and useModalityNLP and useDefaultsV2 and not multipleDendriticBranches and storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and not (useGPUdatabase or useGPUdense or useGPUsparse or useGPUstockSparseTensorDriver or useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver)):
	optimiseTrain100kBenchmark52GB = True	#optional
	optimiseTrain100kBenchmark42GB = False	#optional
else:
	optimiseTrain100kBenchmark52GB = False
	optimiseTrain100kBenchmark42GB = False

optimisationStoreDatabaseResidentCoordinatesAsInt32 = False	#default: False	#orig: False	#~25% database size reduction in RAM (designed for storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam), approx 25% slower train time
if((useGPUstockSparseTensorDriver and executionMode == "train") or (optimiseTrain100kBenchmark52GB or optimiseTrain100kBenchmark42GB)):
	optimisationStoreDatabaseResidentCoordinatesAsInt32 = True
if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
	databaseResidentCoordinateDtype = pt.int32
	databaseResidentCoordinateMinimum = 0
	databaseResidentCoordinateMaximum = pt.iinfo(databaseResidentCoordinateDtype).max
	databaseResidentCoordinateDimensionSizeMaximum = databaseResidentCoordinateMaximum + 1
	databaseResidentPackedIndicesFieldName = "indices"
	databaseResidentPackedValuesFieldName = "values"
	databaseResidentPackedZero = 0
	databaseResidentPackedOne = 1
	databaseResidentPackedRecordRank = 2
	databaseResidentPackedArrayRank = 1
	databaseResidentPackedDeviceType = "cpu"
	databaseResidentPackedSourceRank = 5
	databaseResidentPackedConceptDimension = 3
	databaseResidentPackedFeatureDimension = 4
	databaseResidentPackedExtensionName = "giaann_cpu_packed_sequence_batch"
	databaseResidentPackedExtensionSource = "GIAANNcmn_cpuPackedSequenceBatch.cpp"
	databaseResidentPackedCompilerFlags = ["-O3", "-fopenmp"]
	databaseResidentPackedLinkerFlags = ["-fopenmp"]
	databaseResidentPackedInvalidInput = "Invalid packed training storage: expected canonical finite float32 values, in-range int32 coordinates, contiguous packed records, int64 update keys and matching positive shapes"
	databaseResidentPackedInvalidConfiguration = "Packed training requires CPU RAM-resident connections and a loaded training database"
	if(storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and useGPUdatabase):
		raise RuntimeError("GIAANNcmn_globalDefs error: optimisationStoreDatabaseResidentCoordinatesAsInt32 requires CPU database storage")
if(useDefaultsV2 and executionMode=="train" and storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):	
	optimiseTrainParallelisation1 = True	#default: True	#orig: False	#opt-in: parallel CPU merges of RAM-resident training connection updates only
	if(trainVerifyConnectionNonexistentAcrossBranchesUpgrades and not trainVerifyConnectionNonexistentAcrossBranchesOptimisation1):
		optimiseTrainParallelisation1 = False
	if(optimiseTrainParallelisation1):
		assert arrayIndexPropertiesEfficient==True and arrayIndexPropertiesStrength==True and optimisationArrayIndexPropertiesEfficientSerialConnections==False and optimisationUseCUDAObservedColumnUpdateKernel==False and (trainVerifyConnectionNonexistentAcrossBranches==False or trainVerifyConnectionNonexistentAcrossBranchesOptimisation1) and useTrainDuringInference==False
		parallelisation1ExtensionName = "giaann_cpu_connection_update"
		parallelisation1ExtensionSource = "GIAANNcmn_cpuConnectionUpdate.cpp"
		parallelisation1CompilerFlags = ["-O3", "-fopenmp"]
		parallelisation1LinkerFlags = ["-fopenmp"]
		parallelisation1SourceTensorRank = 5
		parallelisation1SourceBucketDimension = 3
		parallelisation1MergeGrainSize = 1
	optimiseTrainParallelisation2a = True	#default: True	#orig: False	#opt-in: construct temporal training connections directly in canonical sparse order
	optimiseTrainParallelisation2b = True	#default: True?	#orig: False	#opt-in: fuse connection-delta coordinate mapping and source-bucket lookup on CPU
	optimiseTrainParallelisation2c = True	#default: True?	#orig: False	#opt-in: split large source merges into bounded parallel tasks
	optimiseTrainParallelisation2d = True	#default: True?	#orig: False	#opt-in: search new coordinates and bulk-copy unchanged spans; share unchanged COO indices
	optimiseTrainParallelisation2e = True	#default: True	#orig: False	#opt-in: merge stored neuron updates by column without gathering historical tensors
	optimiseTrainParallelisation2f = not useContextRoutedBranches and not useTargetRoutedBranches	#vectorised preparation supports a single branch
	if(trainVerifyConnectionNonexistentAcrossBranchesUpgrades):
		optimiseTrainParallelisation2f = False
		if(not trainVerifyConnectionNonexistentAcrossBranchesOptimisation1):
			optimiseTrainParallelisation2a = False
			optimiseTrainParallelisation2b = False
			optimiseTrainParallelisation2c = False
			optimiseTrainParallelisation2d = False
			optimiseTrainParallelisation2e = False
	if(optimiseTrainParallelisation2a or optimiseTrainParallelisation2b or optimiseTrainParallelisation2c or optimiseTrainParallelisation2d or optimiseTrainParallelisation2e or optimiseTrainParallelisation2f):
		if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
			assert optimiseTrainParallelisation1
		else:
			assert optimiseTrainParallelisation1 and optimisationStoreDatabaseResidentCoordinatesAsInt32==False
		if(optimiseTrainParallelisation2a):
			assert trainSparseConnectionsTensor and multipleDendriticBranchesBinaryTree==False and trainSelectMostSimilarBranch==False and modalityName == "NLP"
		if(optimiseTrainParallelisation2e):
			assert storeDatabaseGlobalFeatureNeuronsInRam==False and optimisationArrayIndexPropertiesEfficientSerialNeurons==False
		if(optimiseTrainParallelisation2f):
			assert multipleDendriticBranches==False and trainSequenceObservedColumnsUseSequenceFeaturesOnly==True and trainSequenceObservedColumnsMatchSequenceWords==True and modalityName == "NLP"
		parallelisation2ExtensionName = "giaann_cpu_parallelisation2"
		parallelisation2ExtensionSource = "GIAANNcmn_cpuParallelisation2.cpp"
		parallelisation2CompilerFlags = ["-O3", "-fopenmp"]
		parallelisation2LinkerFlags = ["-fopenmp"]
		parallelisation2MergeChunkEntries = 4096
		parallelisation2KernelGrainSize = 1
		parallelisation2MappingGrainSize = 1024
		parallelisation2MaximumSegments = 63
		parallelisation2NeuronBucketDimension = 3
		parallelisation2TemporalModeNone = 0
		parallelisation2TemporalModeColumns = 1
		parallelisation2TemporalModeFeatures = 2
		parallelisation2TemporalModeCombined = 3
	optimiseTrainParallelisation3a = True	#default: True	#orig: False	#opt-in: ordered byte-span matching for subword parent tokens
	if(not sentencePredictions):
		optimiseTrainParallelisation3b = True	#default: True	#orig: False	#opt-in: bounded ordered article preparation in separate CPU processes
	else:
		optimiseTrainParallelisation3b = False
	optimiseTrainParallelisation3c = True	#default: True	#orig: False	#opt-in: bulk preparation of CPU RAM-resident source tensors
	optimiseTrainParallelisation3d = True	#default: True	#orig: False	#opt-in: reuse training sequence tokens and concept boundaries; omit inference-only maps
	if(optimiseTrainParallelisation3a or optimiseTrainParallelisation3b or optimiseTrainParallelisation3c or optimiseTrainParallelisation3d):
		if(optimiseTrainParallelisation3a):
			assert tokeniserSubword==True
		if(optimiseTrainParallelisation3b):
			assert sentencePredictions==False and trainSetStartOffsetSequences==0 and useGPUdense==False and useGPUsparse==False and useGPUdatabase==False
			parallelisation3WorkerCount = 2
			parallelisation3TrainingThreads = 2
			parallelisation3PrefetchArticles = 8
			parallelisation3WorkerThreads = 1
			parallelisation3WorkerModule = "GIAANNnlp_parallelisation3Worker"
			parallelisation3WorkerReady = "ready"
			parallelisation3WorkerResult = "result"
			parallelisation3WorkerError = "error"
			parallelisation3WorkerStop = "stop"
			parallelisation3PickleProtocol = 5
			parallelisation3WorkerTimeoutSeconds = 300	#active transfers and parent waits only; no worker idle timeout
			parallelisation3MessageHeaderFormat = "!Q"
			parallelisation3MaximumMessageBytes = 256 * 1024 ** 2
			parallelisation3ThreadEnvironmentVariables = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS")
		if(optimiseTrainParallelisation3c):
			if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
				if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam or useGPUdatabase or useGPUsparse):
					raise RuntimeError(databaseResidentPackedInvalidConfiguration)
			else:
				assert optimisationStoreDatabaseResidentCoordinatesAsInt32==False
			parallelisation3SourceTensorRank = 5
			parallelisation3SourceConceptDimension = 3
			parallelisation3SourceFeatureDimension = 4
		if(optimiseTrainParallelisation3d):
			assert trainSequenceObservedColumnsMatchSequenceWords
else:
	optimiseTrainParallelisation1 = False
	optimiseTrainParallelisation2a = False
	optimiseTrainParallelisation2b = False
	optimiseTrainParallelisation2c = False
	optimiseTrainParallelisation2d = False
	optimiseTrainParallelisation2e = False
	optimiseTrainParallelisation2f = False
	if(useDefaultsV2):
		optimiseTrainParallelisation3a = False
	else:	#executionMode != "train" or storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam=False
		optimiseTrainParallelisation3a = True
		if(optimiseTrainParallelisation3a):
			assert tokeniserSubword==True
	optimiseTrainParallelisation3b = False
	optimiseTrainParallelisation3c = False
	optimiseTrainParallelisation3d = False

optimiseTrainConnectionOverlay = False	#default: False	#CPU RAM training: update touched coordinates without repeatedly copying historical connections
if(optimiseTrainConnectionOverlay):
	trainConnectionOverlayExtensionName = "giaann_cpu_connection_overlay"
	trainConnectionOverlayExtensionSource = "GIAANNcmn_cpuConnectionOverlay.cpp"
	trainConnectionOverlayCompilerFlags = ["-O3", "-fopenmp"]
	trainConnectionOverlayLinkerFlags = ["-fopenmp"]
	trainConnectionOverlayMinimumEntries = 4096
	trainConnectionOverlayCompactionFraction = 0.25
	trainConnectionOverlayGrainSize = 1
	trainConnectionOverlayMaterialiseBatchSize = 256
	trainConnectionOverlayInvalidConfiguration = "optimiseTrainConnectionOverlay requires fixed-vocabulary NLP strength-only CPU RAM training with optimisations 1, 2b and 3c, without branch verification/selection, auxiliary neurons or train-during-inference"
	trainConnectionOverlayInvalidInput = "Invalid training connection overlay input: expected canonical finite float32 CPU sparse COO, unique sources, in-range coordinates and non-shrinking shapes"
	if(executionMode != "train" or not optimiseTrainParallelisation1 or not optimiseTrainParallelisation2b or not optimiseTrainParallelisation3c or not arrayIndexPropertiesEfficient or optimisationStoreDatabaseResidentCoordinatesAsInt32 or trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or auxiliaryNeurons or useTrainDuringInference or not useModalityNLP or not useDedicatedConceptListsSubword or not useDedicatedFeatureListsSubword):
		raise RuntimeError(trainConnectionOverlayInvalidConfiguration)
	if(type(trainConnectionOverlayMinimumEntries) is not int or trainConnectionOverlayMinimumEntries <= 0 or type(trainConnectionOverlayCompactionFraction) not in (int, float) or not math.isfinite(trainConnectionOverlayCompactionFraction) or trainConnectionOverlayCompactionFraction <= 0 or type(trainConnectionOverlayGrainSize) is not int or trainConnectionOverlayGrainSize <= 0 or type(trainConnectionOverlayMaterialiseBatchSize) is not int or trainConnectionOverlayMaterialiseBatchSize <= 0):
		raise ValueError(trainConnectionOverlayInvalidInput)

if(executionMode == "train"):
	optimiseTrainSequenceBatch = not useContextRoutedBranches and not useTargetRoutedBranches and not useDrawNetworkIndependently	#context routing requires occurrence-level assignment
else:
	optimiseTrainSequenceBatch = False
if(trainVerifyConnectionNonexistentAcrossBranchesUpgrades):
	optimiseTrainSequenceBatch = False
if(trainContinuouslyPruneLowConnections and not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and executionMode != "inference" and not useDrawNetworkIndependently):
	# Disk training saves each sequence. Cache the file index while loading a column's sources.
	optimiseTrainSequenceBatch = False
	optimisationGetFeatureConnectionsForSourceFeatureCache = True
if(optimiseTrainSequenceBatch):
	trainSequenceBatchSize = 1024	#maximum trained sequences per commit; final partial batches are always committed
	trainSequenceBatchMaxPendingEntries = 32 * 1024 * 1024	#combined connection/neuron delta entries; reject a single sequence exceeding this bound
	trainSequenceBatchExtensionName = "giaann_cpu_sequence_batch"
	trainSequenceBatchExtensionSource = "GIAANNcmn_cpuSequenceBatch.cpp"
	trainSequenceBatchCompilerFlags = ["-O3", "-fopenmp"]
	trainSequenceBatchLinkerFlags = ["-fopenmp"]
	trainSequenceBatchZero = 0
	trainSequenceBatchOne = 1
	trainSequenceBatchBucketDimension = 3
	trainSequenceBatchNeuronConceptDimension = 2
	trainSequenceBatchNeuronFeatureDimensions = (3,)
	trainSequenceBatchConnectionFeatureDimensions = (3, 5)
	trainSequenceBatchGrainSize = 1
	trainSequenceBatchUpdateMode = "default"
	trainSequenceBatchDeviceType = "cpu"
	trainSequenceBatchExecutionMode = "train"
	trainSequenceBatchPrepareTiming = "trainSequenceBatch:prepare"
	trainSequenceBatchCommitTiming = "trainSequenceBatch:commit"
	trainSequenceBatchInvalidConfiguration = "optimiseTrainSequenceBatch requires fixed-vocabulary, single-branch, strength-only NLP CPU RAM training with optimisations 1, 2a, 2b, 2e and 3c; overlay, branch selection/verification, auxiliary learning, sequence context, drawing and train-during-inference are unsupported"
	trainSequenceBatchInvalidInput = "Invalid training sequence batch: expected canonical float32 CPU COO tensors, sorted unique source keys, valid coordinates and fixed positive dimensions"
	trainSequenceBatchInvalidLimit = "Training sequence batch size and entry limit must be positive integers; a sequence must fit the entry limit"
	trainSequenceBatchInvalidState = "Training sequence batch requires one healthy RAM-resident training database, one caller thread, and consistent column identities and dimensions"
	trainSequenceBatchFailed = "Training sequence batch commit failed; database access and further training are prohibited"
	optimiseTrainFusedSequenceUpdates = True	#default: True	#orig: False	#construct mapped sparse neuron/connection packets directly; requires optimiseTrainSequenceBatch
	optimiseTrainConceptMetadata = True	#default: True	#orig: False	#construct concept boundaries using index lists instead of scalar tensor operations
	optimiseTrainDeferredSourcePreparation = True	#default: True	#orig: False	#prepare the union of sources once per commit; requires fused sequence updates
	optimiseTrainLargeBatches = True	#default: True	#orig: False	#larger sequence/entry limits; trades RAM and commit latency for throughput
	optimiseTrainPreparationWorkers = True	#default: True	#orig: False	#two training threads and six NLP processes; requires at least eight available CPUs
	optimiseTrainCommitThreads = True	#default: True	#orig: False	#temporarily use the allocated NLP cores for sparse commits
	optimiseTrainLightweightWorkers = True	#default: True	#orig: False	#share minimal article preparation without importing the training network in workers
	optimiseTrainWorkerExit = True	#default: True	#orig: False	#exit successful isolated preparation workers after protocol/socket cleanup
	if(optimiseTrainFusedSequenceUpdates or optimiseTrainConceptMetadata or optimiseTrainDeferredSourcePreparation or optimiseTrainLargeBatches or optimiseTrainPreparationWorkers or optimiseTrainCommitThreads or optimiseTrainLightweightWorkers or optimiseTrainWorkerExit):
		trainOptimisationsInvalidConfiguration = "Second-stage training optimisations require optimiseTrainSequenceBatch and their documented configuration dependencies"
		if(not optimiseTrainSequenceBatch):
			raise RuntimeError(trainOptimisationsInvalidConfiguration)
	if(optimiseTrainFusedSequenceUpdates):
		trainFusedExtensionName = "giaann_cpu_fused_sequence"
		trainFusedExtensionSource = "GIAANNcmn_cpuFusedSequence.cpp"
		trainFusedSourceRank = 5
		trainFusedConnectionRank = 6
		trainFusedPropertyDimension = 0
		trainFusedBranchDimension = 1
		trainFusedSegmentDimension = 2
		trainFusedBucketDimension = 3
		trainFusedTargetConceptDimension = 4
		trainFusedTargetFeatureDimension = 5
		trainFusedInvalidInput = "Invalid fused sequence update: expected CPU int64 ordered nonoverlapping concept intervals containing their concepts, valid fixed-vocabulary maps, finite float32 proximity weights and combined SANI segments"
	if(optimiseTrainConceptMetadata):
		trainConceptMetadataInvalidInput = "Invalid training concept metadata: expected sorted unique in-range concept positions and complete delimiter lists"
	if(optimiseTrainDeferredSourcePreparation):
		trainDeferredPreparationInvalidInput = "Invalid deferred source preparation: expected nonempty in-range integer source sets, resident columns and consistent database/column identities"
	if(optimiseTrainLargeBatches):
		trainLargeBatchSize = 4096
		trainLargeBatchMaxPendingEntries = 64 * 1024 * 1024
		trainSequenceBatchSize = trainLargeBatchSize
		trainSequenceBatchMaxPendingEntries = trainLargeBatchMaxPendingEntries
	if(optimiseTrainPreparationWorkers):
		trainPreparationWorkerCount = 6
		trainPreparationTrainingThreads = 2
		trainPreparationPrefetchArticles = 24
		if(useGPUstockSparseTensorDriver):
			trainPreparationWorkerCount = 2
			trainPreparationPrefetchArticles = 4
		elif(optimiseTrain100kBenchmark52GB):
			trainPreparationWorkerCount = 6
			trainPreparationPrefetchArticles = 12
		elif(optimiseTrain100kBenchmark42GB):
			trainPreparationWorkerCount = 2
			trainPreparationPrefetchArticles = 4
		parallelisation3WorkerCount = trainPreparationWorkerCount
		parallelisation3TrainingThreads = trainPreparationTrainingThreads
		parallelisation3PrefetchArticles = trainPreparationPrefetchArticles
	if(optimiseTrainCommitThreads):
		trainCommitThreadDirectory = "/proc/self/task"
		trainCommitThreadsInvalidState = "Training commit threads require the owner thread, a complete positive CPU budget, and an unbound or matching preparation pool"
	if(optimiseTrainLightweightWorkers):
		trainLightweightWorkerDisabledComponents = ["ner", "parser"]
		trainLightweightWorkerInvalidInput = "Invalid lightweight article preparation: expected positive sequence limits and sentencePredictions=False"
	if(optimiseTrainWorkerExit):
		trainWorkerExitSuccessCode = 0
else:
	optimiseTrainFusedSequenceUpdates = False
	optimiseTrainConceptMetadata = False
	optimiseTrainDeferredSourcePreparation = False
	optimiseTrainLargeBatches = False
	optimiseTrainPreparationWorkers = False
	optimiseTrainCommitThreads = False
	optimiseTrainLightweightWorkers = False
	optimiseTrainWorkerExit = False

trainStoreFeatureMapsGlobally = True	#default: True	#orig: False	#True: avoid per-column persistence of global feature index maps; False: preserve legacy per-column map persistence
if not trainStoreFeatureMapsGlobally:
	assert not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam
		

#Draw;
drawSegments = False and useSANI	#optional
drawBranches = False and multipleDendriticBranches	#optional
drawRelationTypes = False and not arrayIndexPropertiesEfficient	#optional
drawDelimiters = False	#optional
drawDefault = True	#optional
drawNetworkDuringTrainSave = False	#default: False	#save drawn network during train
drawNetworkDuringInferenceSave = False	#True is only for debug
if(executionMode=="train"):
	drawSequenceObservedColumns = False	#default: False	#optional	#draw sequence observed columns (instead of complete observed columns)	#note if !drawSequenceObservedColumns and !trainSequenceObservedColumnsUseSequenceFeaturesOnly, then will still draw complete columns	#optional (will affect which network changes can be visualised)
	if(useDrawNetworkIndependently):
		drawAllColumns = True	#mandatory
	else:
		drawAllColumns = False	#default: False	#optional	#draw all columns in network (only used for automated visualisation; drawNetworkDuringTrainSave)	#requires !drawSequenceObservedColumns
		if(drawAllColumns):
			assert not trainSequenceObservedColumnsUseSequenceFeaturesOnly
else:
	drawSequenceObservedColumns = False	#mandatory
	drawAllColumns = False	#mandatory

drawNetworkSaveFormatVector = True	#default: False	#orig: False	#True: save matplotlib network images as svg instead of png
drawSegmentsTrain = False	#derived
drawSegmentsInference = False	#derived
drawBranchesTrain = False	#derived
drawBranchesInference = False	#derived
drawRelationTypesTrain = False	#derived
drawRelationTypesInference = False	#derived
drawDelimitersTrain = False	#derived
drawDelimitersInference = False	#derived
drawDefaultTrain = False	#derived
drawDefaultInference = False	#derived
if(drawSegments):
	drawSegmentsTrain = True 	#draws connection colours based on their target node incoming segment index
	drawSegmentsInference = False	#False: draw activation status
elif(drawBranches):
	drawBranchesTrain = True 	#draws connection colours based on their target node incoming dendritic branch index
	drawBranchesInference = False 	#False: draw activation status
elif(drawRelationTypes):
	drawRelationTypesTrain = True	#draws feature neuron and connection relation types in different colours
	drawRelationTypesInference = False	#False: draw activation status
elif(drawDelimiters):
	drawDelimitersTrain = True	#draws feature neuron column delimiters (and their external connections) in different colours
	drawDelimitersInference = False		#False: draw activation status
elif(drawDefault):
	drawDefaultTrain = True	#standard colours (prime concept feature neurons in blue and instance feature neurons in cyan)
	drawDefaultInference = True	#False: draw activation status
else:
	printe("warning: draw scheme not defined")

drawNetworkDuringTrainSaveFilenamePrepend = "GIAANNproto1xAllColumnsTrainSequenceIndex"
drawNetworkDuringInferenceSaveFilenamePrepend = "GIAANNproto1xSequenceObservedColumnsInferenceTokenIndex"
drawNetworkIndependentSaveFilename = "GIAANNproto1xAllColumnsDraw"
drawHighResolutionFigure = True	#required for inference debug
ignoreNewlineCharacters = True
drawSparseArrays = True	#default: True	#orig: False	#can draw sequences contained within larger databases without running out of memory (due to densifying arrays). drawEfficient=True is required to draw even large sized databases (>10000 neurons)
if(trainSequenceObservedColumnsMatchSequenceWords):
	#sumChangesToConceptNeuronSequenceInstances = True	#mandatory	#for multiple instances of concept in sequence, need to take the sum of the changes between the existing and modified arrays for each instance of a same concept in the sequence
	assert not drawSequenceObservedColumns, "trainSequenceObservedColumnsMatchSequenceWords does not currently support drawSequenceObservedColumns; requires concept_name_to_index (i.e. one-to-one mapping between name and feature index in SequenceObservedColumns arrays) etc"
drawRelationTypesConnectionsFromSource = True	#orig: False	#required for useSANIfeaturesAndColumns only


#Algorithm preferences (normalisation, permanence etc);
inferenceNormaliseColumnSelectionByFeatureConnections = False  	#default: False		#cannot select one column over another if column activations are perfectly normalised with respect to each other	#see HFconnectionMatrixAlgorithmNormalise
if(inferenceNormaliseColumnSelectionByFeatureConnections):
	inferenceNormaliseColumnSelectionByFeatureConnectionsStrength = False	#else normalise column selection by number connections
inferenceNormaliseFeatureSelectionByFeatureConnections = False	#default: False
if(inferenceNormaliseFeatureSelectionByFeatureConnections):
	inferenceNormaliseFeatureSelectionByFeatureConnectionsStrength = True	#mandatory
trainConnectionStrengthNormaliseWrtContextLength = True	#default: True
if(trainConnectionStrengthNormaliseWrtContextLength):
	trainConnectionStrengthProximityScale = 10.0	#default: 10.0	#connection-strength contribution at zero distance
	trainConnectionStrengthProximityExponent = 1.0	#default: 1.0	#0.0: uniform, 0.5: gentle decay, 1.0: inverse distance, 2.0: inverse-square distance
	trainConnectionStrengthProximityDistanceOffset = 1.0	#mandatory: 1.0	#prevents division by zero while preserving the zero-distance scale
	if(not isinstance(trainConnectionStrengthProximityScale, (int, float)) or isinstance(trainConnectionStrengthProximityScale, bool) or not math.isfinite(trainConnectionStrengthProximityScale) or trainConnectionStrengthProximityScale <= 0.0):
		raise RuntimeError("GIAANNcmn_globalDefs error: trainConnectionStrengthProximityScale must be a finite number > 0")
	if(not isinstance(trainConnectionStrengthProximityExponent, (int, float)) or isinstance(trainConnectionStrengthProximityExponent, bool) or not math.isfinite(trainConnectionStrengthProximityExponent) or trainConnectionStrengthProximityExponent < 0.0):
		raise RuntimeError("GIAANNcmn_globalDefs error: trainConnectionStrengthProximityExponent must be a finite number >= 0")
	if(not isinstance(trainConnectionStrengthProximityDistanceOffset, (int, float)) or isinstance(trainConnectionStrengthProximityDistanceOffset, bool) or not math.isfinite(trainConnectionStrengthProximityDistanceOffset) or trainConnectionStrengthProximityDistanceOffset <= 0.0):
		raise RuntimeError("GIAANNcmn_globalDefs error: trainConnectionStrengthProximityDistanceOffset must be a finite number > 0")
trainDecreasePermanenceOfInactiveFeatureNeuronsAndConnections = False	#default: True
trainConnectionStrengthIncreaseColumnInternal = False	#not required as internal column nodes will be predicted unless current node is a reference set delimiter

if(trainConnectionStrengthIncreaseColumnInternal):
 	trainIncreaseColumnInternalConnectionsStrengthModifier = 10.0
# Define constants for permanence and activation trace	#TODO: train hyperparameters
z1 = 3  # Initial permanence value	
z2 = 1  # Decrement value when not activated
if(inferenceActivationFunction):
	j1 = 1 #default: 1
else:
	j1 = 0.5	#default: 0.5	#orig: 5   # Activation trace duration
	

#Mandatory vars;
useSaveData = True	#save data is required to allow consecutive sequence training and inference (because connection data are stored in observed columns, which are refreshed every sequence)
useParallelProcessing = True	#mandatory (else restore original code pre-GIAANNproto1b3a)
randomiseColumnFeatureXposition = True	#shuffle x position of column internal features such that their connections can be better visualised


#print vars (Information);
if(useAutoresearch):
	printTrainSequenceBar = True
	printEvalSequenceBar = True
else:
	printTrainSequenceBar = True	#default: True	#orig: False	#print each training sequence iteration using standard tqdm bar
	if(inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or useQuickExecution):
		printEvalSequenceBar = False	#default: False	#False: print actual predicted sequences not conditioned on target tokens (only prompt targets tokens)
	else:
		printEvalSequenceBar = True	#default: True	#orig: False	#True: print each eval sequence iteration using standard tqdm bar
if(useBenchmark):
	printTimeDatabaseLoadSaveTimes = True
	printRamMaxUsage = True
else:
	printTimeDatabaseLoadSaveTimes = False
	printRamMaxUsage = False
if(useDrawNetworkIndependently):
	printCountTotalParameters = True	#count number of connections in network
else:
	printCountTotalParameters = False	
printInferenceTop1Accuracy = True	#default: True	#print inference top-1 accuracy
printInferenceTop1AccuracyBitsPerByte = False	#dependent var
printInferenceTop1AccuracyBitsPerByteModified = False	#dependent var
inferenceTop1AccuracyBitsPerByteTextEncoding = "utf-8"
if(printInferenceTop1Accuracy):
	printInferenceTop1AccuracyBitsPerByte = False	#default: False	#print inference top-1 accuracy in BPB
	if(printInferenceTop1AccuracyBitsPerByte):
		assert not inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures, "printInferenceTop1AccuracyBitsPerByte requires inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures=False"
		assert not inferenceBeamSearch, "printInferenceTop1AccuracyBitsPerByte requires inferenceBeamSearch=False"
		if(printInferenceTop1AccuracyBitsPerByte):
			printInferenceTop1AccuracyBitsPerByteModified = True	#default: True	#print inference top-1 accuracy in modified BPB

if(useAutoresearch):
	printTotalFeatures = False
	printConfiguration = True
	printHeaderDuringInferencePredict = False
	printPredictionsDuringInferencePredict = False
else:
	printTotalFeatures = True	#print c+f upon load
	printConfiguration = True	#print common global defs configuration
	if(printEvalSequenceBar):
		printHeaderDuringInferencePredict = False
		printPredictionsDuringInferencePredict = False
	else:
		printHeaderDuringInferencePredict = True
		printPredictionsDuringInferencePredict = True
printPredictionsDuringInferencePredictBeamSearch = False
printSequenceConceptAssignment = False	#print each training sequence split by column assignment
printSequenceConceptAssignmentByLine = False	#display each column on a new line

printSequenceDefault = False	#default: True	#orig: True
printSequenceRaw = False	#print each training sequence raw text (suitable for inference_prompt.txt generation)
printSequenceDelimiters = False	#print each training sequence with delimiters
printSequencePOS = False	#print each training sequence with POS tags
printSequenceCount = False	#print each training sequence count
if(useModalityOR):
	printSequenceDefault = True
	printTrainSequenceBar = False
	printEvalSequenceBar = False
elif(useModalityNLP):
	if(generateEvalText):
		printSequenceRaw = True
		printTrainSequenceBar = False
	else:
		#these settings are ignored if printTrainSequenceBar/printEvalSequenceBar:
		printSequenceDefault = True
		#printSequenceCount = True

printTrainSequenceBarDescription = "Training sequences"
printTrainSequenceBarUnit = "sequence"
printTrainSequenceBarUpdateStep = 1
printEvalSequenceBarDescription = "Eval sequences"
printEvalSequenceBarUnit = "sequence"
printEvalSequenceBarUpdateStep = 1
printEvalSequenceBarInitialSequenceCount = 0
printPromptSequenceBarDescription = "Prompt sequences"
printPromptSequenceBarUnit = "sequence"
printPromptSequenceBarUpdateStep = 1
printPromptSequenceBarInitialSequenceCount = 0
printSequenceTerminalSafeEscapePrefix16Bit = "\\u"
printSequenceTerminalSafeEscapePrefix32Bit = "\\U"
printSequenceTerminalSafeEscapeCodepointWidth16Bit = 4
printSequenceTerminalSafeEscapeCodepointWidth32Bit = 8
printSequenceTerminalSafeEscapeCodepointMax16Bit = 0xFFFF
printSequenceTerminalSafeEscapeFormatPadPrefix = "0"
printSequenceTerminalSafeEscapeFormatType = "X"
printSequenceTerminalSafeTextEmpty = ""


#Debug vars;

debugDisableDatabaseFileWrite = False	#skip final database saves and auxiliary dataset exports; per-sequence saves in non-RAM mode are unaffected
if(debugDisableDatabaseFileWrite):
	if(executionMode=="trainAndInference"):
		raise RuntimeError("debugDisableDatabaseFileWrite does not support trainAndInference because inference reloads the saved training database")
debugPrintTrainSectionTimes = False	#print per-sequence timing breakdown for key train sections
debugPrintTrainSectionTimesSourceFeatureConnections = False	#print granular source-feature-connection timings within updateObservedColumnsEfficient
debugPrintRamCurrentUsage = False
debugPrintRamAverageUsage = False
debugPrintRamMaxUsagePhaseLocal = False
if(debugPrintRamMaxUsagePhaseLocal):
	assert not printRamMaxUsage

debugPrintTotalInferenceTokens = False	#print total number of inference tokens in seed phase, prediction phase, and both phases (summed across all sequences) 
debugPrintSpacySectionTimes = False	#print spacy preprocessing times

if(useAutoresearch or printEvalSequenceBar):
	debugWarningInferenceOnConnectivityError = False
	debugWarningInferenceOnPredictionTargetMismatch = False
	debugWarningInferenceNoDelimiterDetectedBetweenConceptTokens = False
else:
	debugWarningInferenceOnConnectivityError = True
	debugWarningInferenceOnPredictionTargetMismatch = True
	debugWarningInferenceNoDelimiterDetectedBetweenConceptTokens = True
debugTerminateInferenceOnPredictionTargetMismatch = False
debugTerminateInferenceOnNoPredictionCandidatesAvailable = False
debugTerminateOnConceptColumnsDelimitByPOSwarning = False
if(not useAutoresearch):
	if(not printSequenceRaw):
		debugTerminateOnConceptColumnsDelimitByPOSwarning = False	#default: True
if(pretrainConceptColumnsDelimitByPOSenforce):
	debugTerminateOnConceptColumnsDelimitByPOSerror = False
else:
	debugTerminateOnConceptColumnsDelimitByPOSerror = False

debugDeleteGPUcache = False
debugRuntimeReleaseGPUMemory = False	#default: False	#aggressively release cached CUDA memory after sequence processing	#results in significant performance drop
debugRuntimeReleaseGPUMemoryEverySequenceCount = 1	#default: 1	#only apply release every N processed sequences
if(debugRuntimeReleaseGPUMemory):
	assert debugRuntimeReleaseGPUMemoryEverySequenceCount > 0, "debugRuntimeReleaseGPUMemoryEverySequenceCount must be > 0"

debugLimitFeatures = False	#can be used to recover database for inference if run out of ram during training
if(debugLimitFeatures):
	debugLimitFeaturesCMax = 207910
	debugLimitFeaturesFMax = 50089

debugOnlyDrawBranchIndexConnections = False
debugOnlyDrawBranchIndexX = 0

debugConnectNodesToNextNodesInSequenceOnly = False
debugConnectColumnsToNextColumnsInSequenceOnly = False
debugDrawNeuronActivations = True
debugReloadGlobalFeatureNeuronsEverySequence = False


#Concept/feature names;
useDedicatedConceptNames = False
useDedicatedConceptNames2 = False
if usePOS:
	useDedicatedConceptNames = True
	if(useDedicatedConceptNames):
		#same word can have different pos making it classed as an instance feature or prime concept feature
		useDedicatedConceptNames2 = True	#mandatory
#if usePOS: same word can have different pos making it classed as an instance feature or prime concept feature
variablePrimeConceptFeatureNeuronName = "variablePrimeConceptFeatureNeuron"
variablePrimeConceptFeatureNeuronNameAbbreviation = "VPCFN"
featureIndexPrimeConceptNeuron = 0


#Inference prediction selection;
if(useInference):
	inferenceDuringTrainAdjustSynapseStrength = False	#derived var
	inferenceDuringTrainAdjustSynapseStrengthBiasTimingCalculations = False		#derived var
	if(useTrainDuringInference):
		useInferenceDuringTrainAdjustSynapseStrength = False	#default: False
		if(useInferenceDuringTrainAdjustSynapseStrength):
			if(executionMode=="inference" or executionMode=="trainDuringInference"):
				inferenceDuringTrainAdjustSynapseStrengthBiasTimingCalculations = True		#default:True #orig: False	#adjusts individual segment activations during total neuron activation value calculation based on the strength of each activated connected synapse (not only their last recorded activation time; inferenceUseNeuronFeaturePropertiesTime). . note if inferenceConnectionsStrengthBoolean=False, this is the only time the numerical synapse connection strength values are actually used (beyond their converted boolean values; 1.0/0.0).
				#assumes inferenceDuringTrainAdjustSynapseStrength during train
			if(executionMode=="trainDuringInference"):
				inferenceDuringTrainAdjustSynapseStrength = True	#default: True	#orig: False
				if(inferenceDuringTrainAdjustSynapseStrength):
					#implements pseudo spike-timing-dependent plasticity (STDP): if the presynaptic neuron fires shortly before the postsynaptic neuron fires, the synapse is strengthened. if the presynaptic neuron fires shortly after the postsynaptic neuron fires, the synapse is weakened. additional rule: if the presynaptic neuron fires a significant time before the postsynaptic neuron fires (and is thus also unassociated with its firing), the synapse is weakened.
					inferenceDuringTrainAdjustSynapseStrengthDecrementInference = True	#default:True #orig: False	#synapses which are activated both during both the a) inference phase and b) train phase of useTrainDuringInference, are decremented. #note this is an efficient implementation functionally equivalent to inferenceDynamicSynapseStrengthDecrementUntrained.
					if(inferenceDuringTrainAdjustSynapseStrengthDecrementInference):
						inferenceDuringTrainDecrementNonlinear = True	#apply non linear decrement (use same algorithm as inferenceDecrementActivationsNonlinear)
						inferenceDuringTrainDecrement = 0.1		#CHECKTHIS - assumes connection strength increment == 1.0
					inferenceDuringTrainAdjustSynapseStrengthIncrementTrain = True	#mandatory:True	#already implemented by default (train increments connection strengths).	#synapses activated during train phase of useTrainDuringInference are incremented.	#note connection strengths can still grow past 1.0 during training (unless trainConnectionStrengthLimitMax or trainConnectionStrengthLimitTanh is enabled).
					inferenceDuringTrainConnectionStrengthActiveThreshold = 0.0
					inferenceDuringTrainConnectionStrengthMinimum = 0.0
					inferenceDuringTrainConnectionIndexBranch = 0
					inferenceDuringTrainConnectionIndexSegment = 1
					inferenceDuringTrainConnectionIndexSourceConcept = 2
					inferenceDuringTrainConnectionIndexSourceFeature = 3
					inferenceDuringTrainConnectionIndexTargetConcept = 4
					inferenceDuringTrainConnectionIndexTargetFeature = 5
					inferenceDuringTrainConnectionTensorRank = 6
					inferenceDuringTrainMinimumIndex = 0
					inferenceDuringTrainFirstTensorElementIndex = 0
					inferenceDuringTrainGatherIndexTensorRank = 1
					inferenceDuringTrainTargetConnectionIndexBranch = 0
					inferenceDuringTrainTargetConnectionIndexSegment = 1
					inferenceDuringTrainTargetConnectionIndexTargetConcept = 2
					inferenceDuringTrainTargetConnectionIndexTargetFeature = 3
					inferenceDuringTrainTargetConnectionTensorRank = 4
	if(inferenceLeakyIntegrateAndFire):
		inferenceDeactivateSomaUponPrediction = True	#default: True
		inferenceDeactivateLastColumnSegmentUponPrediction = False	#derived var; enabled below only after the SANI segment layout is known
		inferenceDeactivateSegmentsUponPrediction = False	#default: False
		inferenceDecrementActivationsSoma = True	#default: True
		inferenceDecrementActivationsSomaNonlinear = True
		inferenceDecrementActivationsLastColumnSegment = True	#default: True	#orig: False
		inferenceDecrementActivationsLastColumnSegmentNonlinear = True
		inferenceEvaluateTrainSetDeactivateActivationsSoma = True	#default:True #orig: False	#deactivate soma activations every token (enforce exact timings) - under development (not high performance)
		if(inferenceEvaluateTestSet or not inferenceEvaluateTrainSetDeactivateActivationsSoma):
			if(useBenchmarkDefaultsEvalTestSetOptim):
				inferenceReviewPatch17segmentTimingOptimisation = True	#default: False	#orig: False
				if(debugInferenceMaxSegmentsPropagation):
					inferenceReviewPatch17segmentTimingOptimisation = True
				if(inferenceReviewPatch17segmentTimingOptimisation):
					inferenceDecrementActivationsSomaPerPredictedToken = 1.0	#default: 1.0
					inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn = 1.0	#default: 1.0
				else:
					inferenceDecrementActivationsSomaPerPredictedToken = 0.75	#orig: 0.75
					inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn = 0.75	#orig: 0.75
			else:
				inferenceDecrementActivationsSomaPerPredictedToken = 0.50	#orig: 0.50
				inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn = 0.50	#orig: 0.50
		else:
			inferenceDecrementActivationsSomaPerPredictedToken = 1.0
			inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn = 1.0
		if(not isinstance(inferenceDecrementActivationsSomaPerPredictedToken, (int, float)) or isinstance(inferenceDecrementActivationsSomaPerPredictedToken, bool) or not math.isfinite(inferenceDecrementActivationsSomaPerPredictedToken) or inferenceDecrementActivationsSomaPerPredictedToken < 0.0 or inferenceDecrementActivationsSomaPerPredictedToken > 1.0):
			raise RuntimeError("GIAANNcmn_globalDefs error: inferenceDecrementActivationsSomaPerPredictedToken must be a finite number within [0, 1]")
		if(not isinstance(inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn, (int, float)) or isinstance(inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn, bool) or not math.isfinite(inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn) or inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn < 0.0 or inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn > 1.0):
			raise RuntimeError("GIAANNcmn_globalDefs error: inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn must be a finite number within [0, 1]")
	else:
		inferenceDeactivateNeuronsUponPrediction = True	#default: True
		if(useDefaultsV2):
			inferenceDecrementActivations = True	#default: True
		else:
			inferenceDecrementActivations = False	#orig: False
		if(inferenceDecrementActivations):
			inferenceDecrementActivationsNonlinear = True
			activationDecrementPerPredictedToken = 0.05	#orig: 0.1	#CHECKTHIS
			activationDecrementPerPredictedSequence = 0.5
	if(inferenceSeedNetwork):
		numSeedTokens = numSeedTokensInference	#default: 5	#number of seed tokens in last sequence of inference prompt (remaining tokens will be prediction tokens)
	else:
		numSeedTokens = 0
	kcNetwork = 1	#number of topk columns to target
	kcMax = 1 	#topk next concept column prediction
	kf = 1
	assert kcNetwork==1 and kf==1 and kcMax==1, "multiple prediction column/feature pairs not supported"
	assert useSaveData,  "useInference: useSaveData is required" 


#Database save paths;
conceptColumnsDictFile = databaseFolder + 'conceptColumnsDict.pkl'
conceptFeaturesDictFile = databaseFolder + 'conceptFeaturesDict.pkl'
if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
	auxiliaryNeuronsSimilarWordsFeaturesDictFile = databaseFolder + auxiliaryNeuronsSimilarWordsFeaturesDictFileName
	auxiliaryNeuronsSimilarWordsFeatureWordWeightsByParentWordFile = databaseFolder + auxiliaryNeuronsSimilarWordsFeatureWordWeightsByParentWordFileName
	if(auxiliaryNeuronsAuto):
		if(auxiliaryNeuronsSimilarWordsAuto):
			if(auxiliaryNeuronsSimilarWordsPrimeConceptFeatures):
				auxiliaryNeuronsSimilarWordsPrimeConceptFeaturesDatasetFile = databaseFolder + auxiliaryNeuronsSimilarWordsPrimeConceptFeaturesDatasetFileName
			if(auxiliaryNeuronsSimilarWordsSecondaryConceptFeatures):
				auxiliaryNeuronsSimilarWordsSecondaryConceptFeaturesDatasetFile = databaseFolder + auxiliaryNeuronsSimilarWordsSecondaryConceptFeaturesDatasetFileName
		if(auxiliaryNeuronsSimilarSubwordAuto):
			if(auxiliaryNeuronsSimilarSubwordPrimeConceptFeatures):
				auxiliaryNeuronsSimilarSubwordPrimeConceptFeaturesDatasetFile = databaseFolder + auxiliaryNeuronsSimilarSubwordPrimeConceptFeaturesDatasetFileName
			if(auxiliaryNeuronsSimilarSubwordSecondaryConceptFeatures):
				auxiliaryNeuronsSimilarSubwordSecondaryConceptFeaturesDatasetFile = databaseFolder + auxiliaryNeuronsSimilarSubwordSecondaryConceptFeaturesDatasetFileName
observedColumnsFolderName = 'observedColumns'
observedColumnsDir = databaseFolder + observedColumnsFolderName
observedColumnFolderNamePrefix = 'cIndex'
observedColumnMetadataFileName = 'data.pkl'
observedColumnFeatureConnectionsFolderName = 'featureConnections'
observedColumnSourceFeatureConnectionsFileNamePrefix = 'fIndex'
observedColumnFeatureNeuronsTensorName = 'featureNeurons'
observedColumnLegacyMetadataFileSuffix = '_data.pkl'
observedColumnLegacyFeatureConnectionsTensorNameSuffix = '_featureConnections'
observedColumnLegacyFeatureNeuronsTensorNameSuffix = '_featureNeurons'
observedColumnFeatureConnectionsFormat = 'bySourceFeature.v1'
if(trainVerifyConnectionNonexistentAcrossBranchesOptimisation2):
	observedColumnFeatureConnectionsFormat = branchVerifyPackedFormat
pytorchTensorFileExtension = ".pt"

if(conceptColumnsDelimitByPOS):
	if(detectReferenceSetDelimitersBetweenNouns):
		conceptFeaturesReferenceSetDelimiterDeterministicListFile = databaseFolder + 'conceptFeaturesReferenceSetDelimiterDeterministicList.pkl'
		conceptFeaturesReferenceSetDelimiterProbabilisticListFile = databaseFolder + 'conceptFeaturesReferenceSetDelimiterProbabilisticList.pkl'
	else:
		conceptFeaturesReferenceSetDelimiterListFile = databaseFolder + 'conceptFeaturesReferenceSetDelimiterList.pkl'
globalFeatureNeuronsFile = 'globalFeatureNeurons'
globalFeatureNeuronsFileFull = databaseFolder + globalFeatureNeuronsFile + pytorchTensorFileExtension

saveGlobalFeatureNeuronsRate = 1000


#Common array indices;
arrayIndexPropertiesStrengthIndexTrain = None
arrayIndexPropertiesPermanenceIndexTrain = None
arrayIndexPropertiesActivationIndexTrain = None
arrayIndexPropertiesTimeIndexTrain = None
arrayIndexPropertiesPosIndexTrain = None
arrayIndexPropertiesStrengthIndexInference = None
arrayIndexPropertiesPermanenceIndexInference = None
arrayIndexPropertiesActivationIndexInference = None
arrayIndexPropertiesTimeIndexInference = None
arrayIndexPropertiesPosIndexInference = None
arrayPropertiesListTrain = []
if(arrayIndexPropertiesStrength):
	arrayIndexPropertiesStrengthIndexTrain = len(arrayPropertiesListTrain)
	arrayPropertiesListTrain.append(arrayIndexPropertiesStrengthIndexTrain)
if(arrayIndexPropertiesPermanence):
	arrayIndexPropertiesPermanenceIndexTrain = len(arrayPropertiesListTrain)
	arrayPropertiesListTrain.append(arrayIndexPropertiesPermanenceIndexTrain)
if(arrayIndexPropertiesActivation):
	arrayIndexPropertiesActivationIndexTrain = len(arrayPropertiesListTrain)
	arrayPropertiesListTrain.append(arrayIndexPropertiesActivationIndexTrain)
if(arrayIndexPropertiesTime):
	arrayIndexPropertiesTimeIndexTrain = len(arrayPropertiesListTrain)
	arrayPropertiesListTrain.append(arrayIndexPropertiesTimeIndexTrain)
if(arrayIndexPropertiesPos):
	arrayIndexPropertiesPosIndexTrain = len(arrayPropertiesListTrain)
	arrayPropertiesListTrain.append(arrayIndexPropertiesPosIndexTrain)
arrayNumberOfPropertiesTrain = len(arrayPropertiesListTrain)
arrayPropertiesListInference = []
if(arrayIndexPropertiesStrength):
	arrayIndexPropertiesStrengthIndexInference = len(arrayPropertiesListInference)
	arrayPropertiesListInference.append(arrayIndexPropertiesStrengthIndexInference)
if(arrayIndexPropertiesPermanence):
	arrayIndexPropertiesPermanenceIndexInference = len(arrayPropertiesListInference)
	arrayPropertiesListInference.append(arrayIndexPropertiesPermanenceIndexInference)
if(arrayIndexPropertiesActivationCreateInference):
	arrayIndexPropertiesActivationIndexInference = len(arrayPropertiesListInference)
	arrayPropertiesListInference.append(arrayIndexPropertiesActivationIndexInference)
if(arrayIndexPropertiesTimeCreateInference):
	arrayIndexPropertiesTimeIndexInference = len(arrayPropertiesListInference)
	arrayPropertiesListInference.append(arrayIndexPropertiesTimeIndexInference)
if(arrayIndexPropertiesPos):
	arrayIndexPropertiesPosIndexInference = len(arrayPropertiesListInference)
	arrayPropertiesListInference.append(arrayIndexPropertiesPosIndexInference)
arrayNumberOfPropertiesInference = len(arrayPropertiesListInference)


#SANI settings;
arrayIndexSegmentFirst = 0
inferenceLeakyIntegrateAndFireHasFeatureDendrites = False
enforceSequentialActivationFeatureSegmentsOnly = False #derived var
if(useSANI):
	if(useDefaultsV2):
		SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens = False	#default: False
	else:
		SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens = True	#orig: True	#first feature segment captures all prior train sequence tokens
	SANIcolumnsLinkFirstSegmentToAllPriorTrainSeqTokens = False	#default: False	#orig: False	#first column segment captures all prior train sequence concept columns
	if(modalityName=="OR"):
		useSANIcolumns = False
		useSANIfeatures = True
		useSANIfeaturesAndColumns = False
		if(submodalityName=="image"):
			if(modalityORimageSequenceEncode=="saccades"):
				arrayNumberOfSegments = modalityORimageSnapshotsPerSequence
			elif(modalityORimageSequenceEncode=="distance" or modalityORimageSequenceEncode=="axis" or modalityORimageSequenceEncode=="axes"):
				arrayNumberOfSegments = int(math.ceil(math.sqrt(float((modalityORimageSequenceEncodeDistanceFieldSegments - 1)*(modalityORimageSequenceEncodeDistanceFieldSegments - 1)*2)))) + 1
			elif(modalityORimageSequenceEncode=="none"):
				arrayNumberOfSegments = 1
			else:
				raise RuntimeError("GIAANNcmn_globalDefs error: modalityORimageSequenceEncode must be 'saccades', 'distance', 'axis', 'axes', or 'none'")
		elif(submodalityName=="video"):
			arrayNumberOfSegments = modalityORvideoMaxEncodedSnapshotsPerSequence
	else:
		if(enforceDirectConnectionsSANIminimal):
			useSANIcolumns = False
			useSANIfeatures = True
			useSANIfeaturesAndColumns = False
		else:
			useSANIcolumns = False	#assign segments by concept column proximity to connection target during train (includes internal concept column)
			useSANIfeatures = False #assign segments by feature proximity to connection target during train
			useSANIfeaturesAndColumns = True	#assign segments by column proximity first then feature proximity

		if(debugMultipleFeaturesAndColumnsPerSegment1):
			arrayNumberOfColumnsPerColumnTypeSegment = math.floor(numSeedTokensInference / 2)	#4*1=4 [close to 4]
			arrayNumberOfFeaturesPerFeatureTypeSegment = math.floor(numSeedTokensInference / 2) #4*1+1=5 [close to 5]
			#if(inferenceLeakyIntegrateAndFire):
			#	arrayNumberOfFeaturesPerFeatureTypeSegment += inferenceLeakyIntegrateAndFireSomaSegmentCount	#existing databases counted only feature dendrites here
		elif(debugMultipleFeaturesAndColumnsPerSegment2):
			arrayNumberOfColumnsPerColumnTypeSegment = math.floor(numSeedTokensInference / 2) // 2	#2*2=4 [close to 4]
			arrayNumberOfFeaturesPerFeatureTypeSegment = math.floor(numSeedTokensInference / 2) // 2 #2*2=4 [close to 5]
		elif(debugMultipleFeaturesAndColumnsPerSegment3):
			arrayNumberOfColumnsPerColumnTypeSegment = math.floor(numSeedTokensInference / 2) // 4	#1*3=3 [close to 4]
			arrayNumberOfFeaturesPerFeatureTypeSegment = math.floor(numSeedTokensInference / 2) // 2	#2*3=6 [close to 5]
		else:
			arrayNumberOfColumnsPerColumnTypeSegment = 1	#default: 1 #orig: 1
			arrayNumberOfFeaturesPerFeatureTypeSegment = 1	#default: 1 #orig: 1
		if(inferenceLeakyIntegrateAndFire):
			if(arrayNumberOfFeaturesPerFeatureTypeSegment > 1):
				inferenceDecrementActivationsSomaPerPredictedToken = 0.5
			if(arrayNumberOfColumnsPerColumnTypeSegment > 1):
				inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn = 0.5
		if(useSANIfeaturesAndColumns):
			useSANIfeaturesAndColumnsInternal = True	#default: True	#orig: False	#also include internal columns in column segments (not just external columns)
			#these are highly dependent on numSeedTokensInference and the specific seed text (ie number of features per column);
			if(useDefaultsV2):
				SANIfeaturesAndColumnsDistribution="matchedSegments"	#default: doubleFeatureSegments	#doubleFeatureSegments/matchedSegments
			else:
				SANIfeaturesAndColumnsDistribution="doubleFeatureSegments"	#orig: doubleFeatureSegments
			if(SANIfeaturesAndColumnsDistribution=="doubleFeatureSegments"):
				arrayNumberOfSegmentsColumnType = math.floor(numSeedTokensInference / 4) + 1	#orig: + 1	#min number of concept/column segments (if useSANIfeaturesAndColumnsInternal, includes internal column segment)
				arrayNumberOfSegmentsFeatureType = math.ceil(numSeedTokensInference / 2) + 1 	#number of nearest features to target node
			elif(SANIfeaturesAndColumnsDistribution=="matchedSegments"):
				if(debugMultipleFeaturesAndColumnsPerSegment1):
					arrayNumberOfSegmentsColumnType = 1
					arrayNumberOfSegmentsFeatureType = 1
				elif(debugMultipleFeaturesAndColumnsPerSegment2):
					arrayNumberOfSegmentsColumnType = 2
					arrayNumberOfSegmentsFeatureType = 2
				elif(debugMultipleFeaturesAndColumnsPerSegment3):
					arrayNumberOfSegmentsColumnType = 3
					arrayNumberOfSegmentsFeatureType = 3
				else:
					arrayNumberOfSegmentsColumnType = math.floor(numSeedTokensInference / 2)
					arrayNumberOfSegmentsFeatureType = math.floor(numSeedTokensInference / 2)
					if(inferenceLeakyIntegrateAndFire):
						arrayNumberOfSegmentsFeatureType += inferenceLeakyIntegrateAndFireSomaSegmentCount	#existing databases counted only feature dendrites here	#this adjustment is only required for "matchedSegments" (as default setting since "add proto GIAANNproto2l1a - start option inferenceLeakyIntegrateAndFire")
			arrayNumberOfSegments = arrayNumberOfSegmentsColumnType + arrayNumberOfSegmentsFeatureType
		elif(useSANIcolumns):
			if(multisentencePredictions):
				arrayNumberOfSegmentsColumnType = math.floor(numSeedTokensInference / 4) + 1	#orig: + 1	#* numSentencesPerSequence 	#default: 5	#min number of external and internal column connections to target node
			else:
				arrayNumberOfSegmentsColumnType = math.floor(numSeedTokensInference / 4) + 1	#orig: + 1	#default: 2	#orig:3		#min number of external and internal column connections to target node
					#max number of SANI segments per sequence (= max number of concept columns per sequence - 1)
					#note if arrayNumberOfSegments=3 then;	sIndex=2: sequential segment connections for current column, sIndex=1: adjacent column connections, sIndex=0: preceding column connections
					#must be less than the (total number of concepts in a sequence - total number of concepts in effective predictive seed sequence)
			if(inferenceLeakyIntegrateAndFire):
				arrayNumberOfSegments = arrayNumberOfSegmentsColumnType + inferenceLeakyIntegrateAndFireSomaSegmentCount
			else:
				arrayNumberOfSegments = arrayNumberOfSegmentsColumnType
		elif(useSANIfeatures):
			if(enforceDirectConnectionsSANIminimal):
				arrayNumberOfSegments = 2
			else:
				arrayNumberOfSegments = numSeedTokensInference	#default: 5	#min number of nearest features to target node (note first segment captures all other features)
				#arrayNumberOfSegments = math.ceil(numSeedTokensInference / 2) + 1	#temp for benchmarking compared to useSANIfeaturesAndColumns/useSANIcolumns [remove this]
	
	assert (int(useSANIcolumns) + int(useSANIfeatures) + int(useSANIfeaturesAndColumns)) == 1
	if(inferenceLeakyIntegrateAndFire and (useSANIfeatures or useSANIfeaturesAndColumns)):
		if(useSANIfeatures):
			arrayNumberOfSegmentsFeatureType = arrayNumberOfSegments
		if(type(arrayNumberOfSegmentsFeatureType) is not int or arrayNumberOfSegmentsFeatureType < inferenceLeakyIntegrateAndFireSomaSegmentCount):
			raise ValueError(f"{arrayNumberOfSegmentsFeatureType=}")
		inferenceLeakyIntegrateAndFireHasFeatureDendrites = arrayNumberOfSegmentsFeatureType > inferenceLeakyIntegrateAndFireSomaSegmentCount
		if(not inferenceLeakyIntegrateAndFireHasFeatureDendrites):
			SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens = False	#the soma's direct connections are bounded by the configured width
	if(useSANIfeaturesAndColumns):
		# Train neuron activity on the feature dendrites, or on the soma when it is the sole feature slot.
		arrayNumberOfFeatureSegmentsForNeuronActivation = arrayNumberOfSegmentsFeatureType - int(inferenceLeakyIntegrateAndFireHasFeatureDendrites)
	if(useInference and inferenceLeakyIntegrateAndFire):
		if(useSANIcolumns or useSANIfeaturesAndColumns):
			if(inferenceEvaluateTestSet and not inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
				inferenceDeactivateLastColumnSegmentUponPrediction = True	#default: True	#orig: False
			else:
				inferenceDeactivateLastColumnSegmentUponPrediction = True	#default: True	#orig: False	#affects column internal recurrent referencing of features
		else:
			inferenceDeactivateLastColumnSegmentUponPrediction = False
	if(useInference and inferenceLeakyIntegrateAndFire and inferenceDeactivateLastColumnSegmentUponPrediction and not (useSANIcolumns or useSANIfeaturesAndColumns)):
		raise RuntimeError("GIAANNcmn_globalDefs error: inferenceDeactivateLastColumnSegmentUponPrediction requires inferenceLeakyIntegrateAndFire with column segments")

	if(enforceDirectConnectionsSANI):	#min requirements for enforceDirectConnectionsSANI
		assert not useSANIcolumns	#enforceDirectConnectionsSANI requires last segment to be adjacent feature segment
		if(SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens):
			assert arrayNumberOfSegments >= 2		#note if arrayNumberOfSegments=2 then; sIndex=1: sequential segment connections for adjacent feature, sIndex=0: sequential segment connections for all other feature
			
	if(useSANIfeaturesAndColumns):
		arrayIndexSegmentLast = arrayNumberOfSegments-1	#last feature index
		arrayIndexSegmentInternalColumn = arrayNumberOfSegmentsColumnType-1	#last concept segment/current internal column
		arrayIndexSegmentLastColumn = arrayIndexSegmentInternalColumn
		#arrayIndexSegmentAdjacentColumn = arrayIndexSegmentInternalColumn
	elif(useSANIcolumns):
		arrayIndexSegmentLast = arrayNumberOfSegmentsColumnType-1
		arrayIndexSegmentLastColumn = arrayIndexSegmentLast
		arrayIndexSegmentAdjacentColumn = arrayIndexSegmentLastColumn-1
	elif(useSANIfeatures):
		arrayIndexSegmentLast = arrayNumberOfSegments-1

	'''
	if(useInference):	#no restrictions with useBenchmarkDefaultsEvalTestSet;
		#arrayNumberOfSegments must be <= numSeedTokens (eg with numSeedTokens = 5, segment budget = 5)
		#absolute minimum, for useSANIcolumns (and useSANIfeaturesAndColumns with arrayNumberOfSegmentsColumnType>1), arrayNumberOfSegments must be significantly less than numSeedTokens
		assert arrayNumberOfSegments <= numSeedTokensInference	
	'''
	
	if(inferenceLeakyIntegrateAndFire):
		arrayIndexSegmentSoma = arrayNumberOfSegments-1
		if(inferenceLeakyIntegrateAndFireHasFeatureDendrites):
			arrayIndexSegmentLast = arrayIndexSegmentSoma - inferenceLeakyIntegrateAndFireSomaSegmentCount	#last feature dendrite that propagates into the soma
		algorithmMatrixSANImethod = "leakyIntegrateAndFire"
		enforceSequentialActivation = False
		enforceAllSegmentsMustBeActiveFeatureSegmentsOnly = False
		enforceActivationAcrossSegmentsIgnoreInternalColumn = False
		algorithmMatrixSANIenforceRequirement="enforceLastSegmentMustBeActive"	#default:"enforceLastSegmentMustBeActive"	#orig:"none"	#only activate neuron if last segment active
		if(enforceDirectConnectionsSANI):
			assert algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive", "enforceDirectConnectionsSANI requires enforceLastSegmentMustBeActive"
	else:
		algorithmMatrixSANImethod="enforceActivationAcrossSegments"	#default	#only activate a segment under conditions		
		#algorithmMatrixSANImethod="doNotEnforceActivationAcrossSegments"	#orig	#activate segments without any sequentiality requirement	simply addActivationAcrossSegments	#equivalent to !useSANI
		if(algorithmMatrixSANImethod=="enforceActivationAcrossSegments"):
			#algorithmMatrixSANIenforceRequirement="enforceAnySegmentMustBeActive"	#activate neuron if any segment is active
			algorithmMatrixSANIenforceRequirement="enforceLastSegmentMustBeActive"	#default	#only activate neuron if last segment active
			#algorithmMatrixSANIenforceRequirement="enforceAllSegmentsMustBeActive" #only activate neuron if all segments are active	#if(enforceSequentialActivation) then redundant; use enforceLastSegmentMustBeActive instead
			if(algorithmMatrixSANIenforceRequirement=="enforceAllSegmentsMustBeActive"):
				enforceAllSegmentsMustBeActiveFeatureSegmentsOnly = True	#default: True	#orig: False
			if(enforceDirectConnectionsSANIminimal):
				enforceSequentialActivation = False
			else:
				if(inferenceSegmentTiming == "none" or inferenceSegmentTiming == "biased"):
					enforceSequentialActivation = False #default: False
				elif(inferenceSegmentTiming == "exact" or inferenceSegmentTiming == "seq"):
					enforceSequentialActivation = True	#optional	#default: True #orig: True	#only activation next segment if previous segment activated
				else:
					printe("inferenceSegmentTiming error")
			if(enforceSequentialActivation):
				enforceSequentialActivationFeatureSegmentsOnly = True	#default: True	#orig: True
		else:
			enforceSequentialActivation = False

		enforceActivationAcrossSegmentsIgnoreInternalColumn = False
		if(useSANIcolumns):	
			enforceActivationAcrossSegmentsIgnoreInternalColumn = True	#ignore internal column as this column features do not necessarily have an input from the current column

		if(enforceDirectConnectionsSANI):	#min requirements for enforceDirectConnectionsSANI
			assert algorithmMatrixSANImethod=="enforceActivationAcrossSegments", "enforceDirectConnectionsSANI requires enforceActivationAcrossSegments"
		if(enforceDirectConnectionsSANI):	#min requirements for enforceDirectConnectionsSANI
			assert algorithmMatrixSANIenforceRequirement=="enforceLastSegmentMustBeActive" or algorithmMatrixSANIenforceRequirement=="enforceAllSegmentsMustBeActive", "enforceDirectConnectionsSANI requires enforceLastSegmentMustBeActive or enforceAllSegmentsMustBeActive"
			
else:
	if(inferenceLeakyIntegrateAndFire):
		raise RuntimeError("GIAANNcmn_globalDefs error: inferenceLeakyIntegrateAndFire requires useSANI")
	arrayNumberOfSegments = 1
	algorithmMatrixSANImethod = "NA"
	arrayIndexSegmentLast = 0

if(trainRandomSegmentConnectionLearning):
	if(not useSANI or not (useSANIfeatures or useSANIfeaturesAndColumns)):
		raise ValueError("trainRandomSegmentConnectionLearning requires a feature segment for direct connections")
	trainRandomSegmentDirectIndex = arrayIndexSegmentSoma if inferenceLeakyIntegrateAndFire else arrayIndexSegmentLast

if(multipleDendriticBranchesBinaryTree):
	if(not multipleDendriticBranchesRandom):
		raise RuntimeError("GIAANNcmn_globalDefs error: multipleDendriticBranchesBinaryTree requires multipleDendriticBranchesRandom")
	if(not useSANI):
		raise RuntimeError("GIAANNcmn_globalDefs error: multipleDendriticBranchesBinaryTree requires useSANI")
	if(inferenceLeakyIntegrateAndFire):
		if(arrayIndexSegmentSoma != multipleDendriticBranchesBinaryTreeDepth):
			raise RuntimeError("GIAANNcmn_globalDefs error: multipleDendriticBranchesBinaryTreeDepth must equal the number of dendritic segments")
	else:
		if(arrayNumberOfSegments != multipleDendriticBranchesBinaryTreeDepth):
			raise RuntimeError("GIAANNcmn_globalDefs error: multipleDendriticBranchesBinaryTreeDepth must equal arrayNumberOfSegments")

if(debugInferenceMaxSegmentsPropagation):
	inferenceMaxSegmentsPropagationInvalidConfiguration = "Segment propagation limits require static LIF inference with feature and column segments"
	inferenceMaxSegmentsPropagationInvalidF = "F must be between one and the trained feature segment count"
	inferenceMaxSegmentsPropagationInvalidC = "C must count between zero and all column segments"
	inferenceMaxSegmentsPropagationInvalidTensor = "Expected sparse branch, segment, concept, feature coordinates in the trained layout"
	if(executionMode != "inference" or inferenceTrainFirstSequences or useTrainDuringInference or not inferenceLeakyIntegrateAndFire or not useSANIfeaturesAndColumns):
		raise ValueError(inferenceMaxSegmentsPropagationInvalidConfiguration)
	inferenceMaxSegmentsPropagationTypeF = arrayNumberOfSegmentsFeatureType	#number of nearest feature slots, including the soma
	inferenceMaxSegmentsPropagationTypeC = arrayNumberOfSegmentsColumnType	#nearest column segments, including the internal column when configured
	if(type(inferenceMaxSegmentsPropagationTypeF) is not int or not inferenceLeakyIntegrateAndFireSomaSegmentCount <= inferenceMaxSegmentsPropagationTypeF <= arrayNumberOfSegmentsFeatureType):
		raise ValueError(inferenceMaxSegmentsPropagationInvalidF)
	if(type(inferenceMaxSegmentsPropagationTypeC) is not int or not arrayIndexSegmentFirst <= inferenceMaxSegmentsPropagationTypeC <= arrayNumberOfSegmentsColumnType):
		raise ValueError(inferenceMaxSegmentsPropagationInvalidC)
	inferenceFirstEnabledFeatureSegment = arrayNumberOfSegments - inferenceMaxSegmentsPropagationTypeF
	inferenceFirstEnabledColumnSegment = arrayNumberOfSegmentsColumnType - inferenceMaxSegmentsPropagationTypeC

arrayType = pt.float32	#pt.long	#pt.float32


#Devices;
if(useGPUdense):
	if pt.cuda.is_available():
		deviceDense = pt.device("cuda")
		pt.set_default_device(deviceDense)
	else:
		printe("useGPUdense and !pt.cuda.is_available")
else:
	deviceDense = pt.device("cpu")
if(useGPUsparse):
	if(pt.cuda.is_available()):
		deviceSparse = pt.device("cuda")
	else:
		printe("useGPUsparse and !pt.cuda.is_available")
else:
	deviceSparse = pt.device("cpu")
if(useGPUfileio):
	if(pt.cuda.is_available()):
		deviceFileIO = pt.device("cuda")
	else:
		printe("useGPUfileio and !pt.cuda.is_available")
else:
	deviceFileIO = pt.device("cpu")
if(storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
	if(useGPUdatabase):
		if(not pt.cuda.is_available()):
			printe("useGPUdatabase and !pt.cuda.is_available")
		deviceDatabase = pt.device("cuda")
	else:
		deviceDatabase = pt.device("cpu")
else:
	deviceDatabase = deviceSparse
deviceLoadColumnInference = deviceSparse if (storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and useGPUdatabase != useGPUsparse) else None
deviceLoadColumnInferenceCopy = storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and useGPUdatabase != useGPUsparse

if(optimiseTrainParallelisation1):
	if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam or deviceDatabase.type != "cpu" or deviceSparse.type != "cpu"):
		raise RuntimeError("optimiseTrainParallelisation1 requires RAM-resident connections and CPU database/sparse devices")
	if(not arrayIndexPropertiesEfficient or not arrayIndexPropertiesStrength or arrayType != pt.float32):
		raise RuntimeError("optimiseTrainParallelisation1 requires efficient strength properties and float32 tensors")
if(optimiseTrainParallelisation2a):
	if(deviceDense.type != "cpu"):
		raise RuntimeError("optimiseTrainParallelisation2a requires CPU")
	if(arrayNumberOfSegments > parallelisation2MaximumSegments):
		raise RuntimeError("optimiseTrainParallelisation2a exceeds the configured activation-mask segment limit")
if(optimiseTrainParallelisation2f):
	if(deviceDense.type != "cpu"):
		raise RuntimeError("optimiseTrainParallelisation2f requires CPU")



#Tensor print helpers;
useLovelyTensors = False
if(useLovelyTensors):
	import lovely_tensors as lt
	lt.monkey_patch()
else:
	#pass
	pt.set_printoptions(profile="full")	#pt.set_printoptions(threshold=float('inf'))

def compareSparseArrayDiff(array1, array2):
	return compareDenseArrayDiff(array1.coalesce().values(), array2.coalesce().values())

def compareDenseArrayDiff(array1, array2):
	difference = array1 != array2
	indices = pt.nonzero(difference, as_tuple=False)
	print("Indices of differences:")
	print(indices)

def getTensorSizeInMB(tensor):
	return tensor.element_size() * tensor.nelement() / (1024 ** 2)

def generateDrawSequenceIndex(sequenceWordIndex):
	return str(sequenceWordIndex).zfill(3)


#Draw Network Independently;
drawSubwordAssignedNeuronsOnly = useDrawNetworkIndependently and useModalityNLP and tokeniserSubword	#draw a column/feature pair when any branch segment has positive neuron strength
if(drawSubwordAssignedNeuronsOnly):
	drawNeuronPropertyDimension = 0
	drawNeuronCoordinateRowDimension = 0
	drawNeuronFirstIdentityDimension = 3	#property, branch and segment precede the neuron identity
	drawNeuronStrengthThreshold = 0
	drawNeuronBranchAndSegmentDimensions = (0, 1)	#after selecting the strength property
	drawNeuronStrengthIndexError = "Independent drawing requires a valid neuron strength property index"
	drawNeuronRamNotLoadedError = "Independent drawing requires the observed columns to be loaded before reading the RAM database"
if(useDrawNetworkIndependently):
	drawEfficient = True
else:
	drawEfficient = False
if(drawEfficient):
	drawEfficientFormat3D = True	#default: False	#optional	#True: save standalone drawEfficient large-network output in LDraw .ldr format #False: save in 2D matplotlib .svg format
	if(drawEfficientFormat3D):
		drawEfficientFormat3Dprism = True	#default: False	#True: position standalone drawEfficient 3D columns on a square 2D grid and draw each column as a rectangular prism
	drawEfficientIntracolumnHorizontalOffset = True #default: True	#feature neurons within columns have a horizontal x (or xy) offset applied
	if(drawEfficientIntracolumnHorizontalOffset):
		drawEfficientIntracolumnHorizontalOffsetWidth = 5	#default: 5
	drawEfficientGrid = False	#default: False #draws column feature neuron y positions at their real featureIndex
	drawEfficientCompact = True	#default: True	#better emulates the original draw visualisation of drawEfficient=False (but still not the same as no randomised horizontal position of nodes within columns)
	if(drawEfficientGrid == drawEfficientCompact):
		printe("drawEfficient configuration error: exactly one of drawEfficientGrid or drawEfficientCompact must be True")
	drawEfficientDrawDeadNeurons = True	#default: True	#draw empty columns with no connected neurons

#Training column-segment timing; enable only for fresh training, not continuation of an occurrence-timed checkpoint.
patchTrainColumnStepsRepeatedColumns = False	#default: True	#orig: False	#opt-in: count database column-ID changes; adjacent repeated occurrences take zero column steps
patchTrainColumnStepsDimension = 0
patchTrainColumnStepsRank = 1
patchTrainColumnStepsFirst = 0
patchTrainColumnStepsIncrement = 1
patchTrainColumnStepsConfigurationLabel = "patchTrainColumnStepsRepeatedColumns:"
patchTrainColumnStepsInvalid = "patchTrainColumnStepsRepeatedColumns requires LIF NLP sequence-occurrence columns with valid database column indices"
patchTrainColumnStepsInvalidOccurrences = "patchTrainColumnStepsRepeatedColumns requires matching int64 source/target occurrence vectors within the sequence column range"
if(patchTrainColumnStepsRepeatedColumns):
	if(not useModalityNLP or not inferenceLeakyIntegrateAndFire or not trainSequenceObservedColumnsMatchSequenceWords):
		raise RuntimeError(patchTrainColumnStepsInvalid)


#Inference optimisations workers/chunks;
# generalisedBenchmarkTool delegates to these native inference options.
if(executionMode == "inference" and not useGPUstockSparseTensorDriver and not inferenceTrainFirstSequences and not inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
	optimisationInferenceChunks = True	#default: True	#orig: False #opt-in: evaluate independent prompt lines in fresh CPU processes; preserve the normal inference path when disabled
	optimisationInferenceWorkers = True	#default: True	#orig: False	#opt-in: schedule multiple chunks concurrently; requires optimisationInferenceChunks
else:
	optimisationInferenceChunks = False	#not supported
	optimisationInferenceWorkers = False	#not supported
if(trainDendriticBranchesPredictionErrorCorrection):
	#The chunk worker does not support useTrainDuringInference, including its frozen inference configuration.
	optimisationInferenceChunks = False
	optimisationInferenceWorkers = False
if(optimisationInferenceWorkers and (inferenceBeamSearchObservedSources or inferenceUpgradeObservedSources)):
	optimisationInferenceWorkersUseObservedSourceIndexDirectory = True	#default: True	#share the frozen checkpoint's observed-source index across inference workers
else:
	optimisationInferenceWorkersUseObservedSourceIndexDirectory = False
if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
	inferenceWorkersObservedSourceFolderName = "ObservedSourceIndexDirectory"
	inferenceBeamSearchObservedSourceIndexDirectory = databaseFolder + inferenceWorkersObservedSourceFolderName
	inferenceWorkersObservedSourceBuildingSuffix = ".building"
	inferenceWorkersObservedSourceCheckpointFile = "checkpoint.json"
	inferenceWorkersObservedSourceBuildLabel = "Building the shared observed-source index:"
	inferenceWorkersObservedSourceReadyLabel = "Shared observed-source index ready:"
	inferenceWorkersObservedSourceInvalidBuild = "Invalid observed-source index build directory: "
	inferenceWorkersObservedSourceStaleIndex = "The saved checkpoint has changed. Remove the stale observed-source index before rebuilding: "
inferenceChunksErrorDisabled = "Inference chunk helper requires optimisationInferenceChunks=True"
if(optimisationInferenceChunks):
	inferenceChunksSequenceCount = 25	#maximum independent prompt sequences per fresh process
	inferenceChunksOutputDirectory = None	#None: retain run snapshots, logs and counts in a new system temporary directory; otherwise use this existing directory
	inferenceChunksWorkerThreads = 1	#one Torch/BLAS compute thread per process
if(optimisationInferenceWorkers):
	inferenceWorkersCount = 6	#default: 8	#orig: 8	#limit concurrent inference processes to balance memory use and throughput	#with 400k training samples, inferenceContextLikelihood=True/False: 4/8
if(optimisationInferenceChunks or optimisationInferenceWorkers):
	inferenceChunksZero = 0
	inferenceChunksOne = 1
	inferenceChunksJSONIndent = 2
	inferenceChunksPollSeconds = 0.2
	inferenceChunksStopSeconds = 10
	inferenceChunksEncoding = "utf-8"
	inferenceChunksNewline = "\n"
	inferenceChunksTemporaryPrefix = "giaann-inference-"
	inferenceChunksSourceDirectory = "source"
	inferenceChunksJobsDirectory = "jobs"
	inferenceChunksWorkerFilename = "GIAANNcmn_inferenceChunkWorker.py"
	inferenceChunksConfigFilename = "job.json"
	inferenceChunksManifestFilename = "manifest.json"
	inferenceChunksResultFilename = "result.json"
	inferenceChunksSummaryFilename = "summary.json"
	inferenceChunksPromptFilename = "prompt.txt"
	inferenceChunksLogFilename = "worker.log"
	inferenceChunksCacheDirectory = "cache"
	inferenceChunksTemporaryExtension = ".tmp"
	inferenceChunksJobNameFormat = "chunk{:05d}"
	inferenceChunksIgnorePatterns = ("__pycache__", "*.pyc", ".git")
	inferenceChunksCommonModule = "GIAANNcmn_globalDefs"
	inferenceChunksNLPModule = "GIAANNnlp_globalDefs"
	inferenceChunksOptionLabel = "optimisationInferenceChunks:"
	inferenceChunksSizeLabel = "inferenceChunksSequenceCount:"
	inferenceWorkersOptionLabel = "optimisationInferenceWorkers:"
	inferenceWorkersCountLabel = "inferenceWorkersCount:"
	inferenceChunksMetricNames = ("totalInferenceTop1Matches", "totalInferenceTop1Tokens", "totalInferenceTop1PredictionMatches", "totalInferenceTop1PredictionTokens")
	inferenceChunksDebugMetricNames = ("totalInferenceTokensSeed", "totalInferenceTokensPrediction", "totalInferenceTokensAll")
	inferenceChunksMatchesMetric = inferenceChunksMetricNames[inferenceChunksZero]
	inferenceChunksTokensMetric = inferenceChunksMetricNames[inferenceChunksOne]
	inferenceChunksPredictionMatchesMetric = "totalInferenceTop1PredictionMatches"
	inferenceChunksPredictionTokensMetric = "totalInferenceTop1PredictionTokens"
	inferenceChunksSequenceIndexArgument = 4
	inferenceChunksWorkerArgumentCount = 2
	inferenceChunksGlobPattern = "*"
	inferenceChunksEnvironment = {"OMP_NUM_THREADS": str(inferenceChunksOne), "MKL_NUM_THREADS": str(inferenceChunksOne), "OPENBLAS_NUM_THREADS": str(inferenceChunksOne), "NUMEXPR_NUM_THREADS": str(inferenceChunksOne), "BLIS_NUM_THREADS": str(inferenceChunksOne), "PYTHONDONTWRITEBYTECODE": str(inferenceChunksOne), "PYTHONUNBUFFERED": str(inferenceChunksOne), "CUDA_VISIBLE_DEVICES": ""}
	if(useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver):
		del inferenceChunksEnvironment[gpuCustomSparseTensorDriverVisibleDevices]	#inherit the parent's visible CUDA devices for optional COO offloads
	inferenceChunksPythonPathEnvironment = "PYTHONPATH"
	inferenceChunksMatplotlibEnvironment = "MPLCONFIGDIR"
	inferenceChunksOperationalOverrides = {"inferenceCopyTemplateDatasets": False, "debugDisableDatabaseFileWrite": True}
	inferenceChunksPromptSetting = "inferencePromptFile"
	inferenceChunksStatusRunning = "running"
	inferenceChunksStatusComplete = "complete"
	inferenceChunksStatusFailed = "failed"
	inferenceChunksStatusInterrupted = "interrupted"
	inferenceChunksPlatform = "posix"
	inferenceChunksAuditOpenEvent = "open"
	inferenceChunksAuditOpenFlagsIndex = 2
	inferenceChunksAuditSourceDirectoryIndex = 2
	inferenceChunksAuditTargetDirectoryIndex = 3
	inferenceChunksAuditSinglePathEvents = {"os.remove": 1, "os.rmdir": 1, "os.mkdir": 2, "os.chmod": 2, "os.utime": 3, "os.truncate": None}
	inferenceChunksAuditTwoPathEvents = ("os.rename", "os.link")
	inferenceChunksAuditSymlinkEvent = "os.symlink"
	inferenceChunksAuditProcDescriptors = "/proc/self/fd"
	inferenceChunksErrorJob = "Invalid inference chunk job specification"
	inferenceChunksErrorWorkers = "optimisationInferenceWorkers requires optimisationInferenceChunks=True and a positive integer inferenceWorkersCount"
	inferenceChunksErrorParameters = "inferenceChunksSequenceCount must be a positive integer; inferenceChunksWorkerThreads must equal one"
	inferenceChunksErrorConfiguration = "Inference chunks require static CPU NLP inference, an existing database, independent prompt lines, one epoch, zero sequence offset and top-1 accuracy; training, drawing, grounded evaluation, BPB and autoresearch are unsupported"
	inferenceChunksErrorDatabase = "Inference chunks require existing trained database files: "
	inferenceChunksErrorPrompt = "Inference chunks require a nonempty prompt with at least one sequence long enough for prediction: "
	inferenceChunksErrorOutput = "Inference chunk output must be outside the source repository and trained database"
	inferenceChunksErrorSource = "Inference chunk source snapshot contains a symbolic link: "
	inferenceChunksErrorChanged = "Inference chunk configuration differs from the frozen parent configuration"
	inferenceChunksErrorResult = "Invalid or inconsistent inference chunk result: "
	inferenceChunksErrorWorker = "Inference chunk process failed; inspect "
	inferenceChunksErrorWrite = "Inference chunk attempted to modify a protected input: "
	inferenceChunksErrorCoverage = "Inference chunks must cover the selected prompt exactly once"
	inferenceChunksRunLabel = "Inference chunks run:"
	inferenceChunksSettingsLabel = "Inference chunks (sequences per chunk, concurrent processes):"
	inferenceChunksProgressLabel = "Inference chunks completed:"
	inferenceChunksTimeLabel = "Inference chunks elapsed wall time (seconds):"
	if(executionMode != "inference" or useTrainDuringInference or inferenceTrainFirstSequences or useDrawNetworkIndependently):
		raise RuntimeError(inferenceChunksErrorConfiguration)
if(optimisationInferenceChunks):
	if(type(inferenceChunksSequenceCount) is not int or inferenceChunksSequenceCount <= inferenceChunksZero or type(inferenceChunksWorkerThreads) is not int or inferenceChunksWorkerThreads != inferenceChunksOne):
		raise ValueError(inferenceChunksErrorParameters)
if(optimisationInferenceWorkers):
	if(not optimisationInferenceChunks or type(inferenceWorkersCount) is not int or inferenceWorkersCount <= inferenceChunksZero):
		raise ValueError(inferenceChunksErrorWorkers)
		
		
#inference patches;
inferenceFeatureSegmentWeighting = False	#default: False	#optional fixed gain on feature-distance inputs, including immediate feature-to-soma input
inferenceFeatureSegmentWeight = 2.0	#single benchmark candidate: feature input gain relative to unchanged column inputs
inferenceFeatureSegmentWeightMinimum = 1.0
inferenceFeatureSegmentWeightZero = 0
inferenceFeatureSegmentWeightInvalidConfiguration = "Feature segment weighting requires inference-only hybrid feature/column LIF segments"
inferenceFeatureSegmentWeightInvalidParameter = "Feature segment weight must be a finite number >= 1"
inferenceFeatureSegmentWeightInvalidActivation = "Feature segment weighting requires finite non-negative floating-point sparse LIF activation with the configured segment layout"
if(inferenceFeatureSegmentWeighting):
	if(executionMode != "inference" or not inferenceLeakyIntegrateAndFire or not useSANIfeaturesAndColumns or useTrainDuringInference or inferenceTrainFirstSequences or arrayNumberOfSegmentsColumnType <= inferenceFeatureSegmentWeightZero or arrayNumberOfSegmentsFeatureType <= inferenceFeatureSegmentWeightZero):
		raise RuntimeError(inferenceFeatureSegmentWeightInvalidConfiguration)
	if(type(inferenceFeatureSegmentWeight) not in (int, float) or not math.isfinite(inferenceFeatureSegmentWeight) or inferenceFeatureSegmentWeight < inferenceFeatureSegmentWeightMinimum):
		raise ValueError(inferenceFeatureSegmentWeightInvalidParameter)
if(useBenchmark and executionMode == "inference" and useDefaultsV2 and useModalityNLP and inferenceLeakyIntegrateAndFire and useBenchmarkDefaultsEvalTestSetOptim and (not inferenceBeamSearch or inferenceBeamSearchLikelihood) and (not useContextRoutedBranches or contextRoutedBranchesShared)):
	inferenceContextLikelihood = True	#default: True	#orig: False	#combine the configured source evidence with smoothed contextual likelihoods before LIF candidate selection
else:
	inferenceContextLikelihood = False
if(inferenceContextLikelihood):
	inferenceContextLikelihoodZero = 0
	inferenceContextLikelihoodOne = 1
	inferenceContextLikelihoodPriorWeight = 0.5
	inferenceContextLikelihoodContextWeight = 0.125
	inferenceContextLikelihoodSmoothing = 1.0
	inferenceContextLikelihoodFrequencyCacheColumns = 512
	inferenceContextLikelihoodConnectionRank = 4
	inferenceContextLikelihoodNeuronRank = 4
	inferenceContextLikelihoodBranchDimension = 0
	inferenceContextLikelihoodSegmentDimension = 1
	inferenceContextLikelihoodColumnDimension = 2
	inferenceContextLikelihoodFeatureDimension = 3
	inferenceContextLikelihoodPropertyDimension = 0
	inferenceContextLikelihoodNeuronFeatureDimension = 3
	inferenceContextLikelihoodDevice = stockSparseCUDADevice.type if useGPUstockSparseTensorDriver else "cpu"
	inferenceContextLikelihoodMaximumReduction = "amax"
	inferenceContextLikelihoodRequiredSANI = "enforceLastSegmentMustBeActive"
	inferenceContextLikelihoodExecutionMode = "inference"
	inferenceContextLikelihoodHistoryAttribute = "contextLikelihoodHistory"
	inferenceContextLikelihoodFrequenciesAttribute = "contextLikelihoodFrequencies"
	inferenceContextLikelihoodConfigurationLabel = "inferenceContextLikelihood:"
	inferenceContextLikelihoodInvalidConfiguration = "Context likelihood requires static single-branch CPU NLP LIF inference, continuous proximity-weighted connections, exact feature distances, token aggregation, and no beam search, auxiliary sources, other priors, or BPB"
	inferenceContextLikelihoodInvalidState = "Context likelihood requires an initialised inference database and consecutive source steps within one fixed vocabulary"
	inferenceContextLikelihoodInvalidConnections = "Context likelihood requires valid finite non-negative sparse source strengths with the configured branch and segment layout"
	inferenceContextLikelihoodInvalidEvidence = "Context likelihood requires positive trained candidate frequencies, including configured donor representations, and immediate source evidence when previous-prediction connectivity is required"
	inferenceContextLikelihoodInvalidProxies = "Context likelihood proxy evidence requires unique valid source neurons with finite positive mixture weights summing to one"
	inferenceContextLikelihoodProxyWeightTolerance = 1e-6
	inferenceContextLikelihoodInvalidParameters = "Context likelihood weights must be finite and within [0, 1], smoothing must be finite and positive, and the frequency cache limit must be a positive integer"

	if(executionMode != inferenceContextLikelihoodExecutionMode or not useDefaultsV2 or not useModalityNLP or not inferenceLeakyIntegrateAndFire or not useSANIfeaturesAndColumns or (multipleDendriticBranches and not useTargetRoutedBranches and not (useContextRoutedBranches and contextRoutedBranchesShared)) or not enforceDirectConnectionsSANI or (inferenceBeamSearch and not inferenceBeamSearchLikelihood) or (predictionEnsureConnectedToPreviousPredictionStrict and inferenceInferMissingFeatures and not inferenceStrictMissingFeatureBenchmark) or auxiliaryNeurons or useTrainDuringInference or inferenceTrainFirstSequences or inferenceConnectionsStrengthBoolean or not trainConnectionStrengthNormaliseWrtContextLength or trainConnectionStrengthIncreaseColumnInternal or trainConnectionStrengthPOSdependence or trainConnectionStrengthLimitMax or trainConnectionStrengthLimitTanh or inferenceConnectionStrengthPOSdependence or SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens or algorithmMatrixSANIenforceRequirement != inferenceContextLikelihoodRequiredSANI or useGPUdense or (useGPUsparse and not useGPUstockSparseTensorDriver) or printInferenceTop1AccuracyBitsPerByte):
		raise RuntimeError(inferenceContextLikelihoodInvalidConfiguration)
	inferenceContextLikelihoodHistoryLength = arrayNumberOfSegmentsFeatureType * arrayNumberOfFeaturesPerFeatureTypeSegment
	for inferenceContextLikelihoodWeight in (inferenceContextLikelihoodPriorWeight, inferenceContextLikelihoodContextWeight):
		if(type(inferenceContextLikelihoodWeight) not in (int, float) or not math.isfinite(inferenceContextLikelihoodWeight) or not inferenceContextLikelihoodZero <= inferenceContextLikelihoodWeight <= inferenceContextLikelihoodOne):
			raise ValueError(inferenceContextLikelihoodInvalidParameters)
	if(type(inferenceContextLikelihoodSmoothing) not in (int, float) or not math.isfinite(inferenceContextLikelihoodSmoothing) or inferenceContextLikelihoodSmoothing <= inferenceContextLikelihoodZero or type(inferenceContextLikelihoodFrequencyCacheColumns) is not int or inferenceContextLikelihoodFrequencyCacheColumns <= inferenceContextLikelihoodZero):
		raise ValueError(inferenceContextLikelihoodInvalidParameters)
	
	if(not inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures):
		inferenceColumnLikelihood = True	#default: True	#read trained column evidence beyond the local feature window
		inferenceLikelihoodCalibration = True	#default: True	#square-root calibration before token aggregation
		inferenceLikelihoodCalibrationInvalidConfiguration = "Likelihood calibration requires the local context likelihood scorer"
		if(inferenceLikelihoodCalibration):
			inferenceLikelihoodCalibrationExponent = 0.5
			inferenceLikelihoodCalibrationMinimumExponent = 0.0
			inferenceLikelihoodCalibrationMaximumExponent = 1.0
			inferenceLikelihoodCalibrationInvalidExponent = "Likelihood calibration exponent must be finite and within (0, 1]"
			inferenceLikelihoodCalibrationConfigurationLabel = "inferenceLikelihoodCalibration:"
			inferenceLikelihoodCalibrationExponentLabel = "inferenceLikelihoodCalibrationExponent:"
		inferenceColumnLikelihoodInvalidConfiguration = "Column likelihood requires the local context likelihood and hybrid LIF segments"
		if(inferenceColumnLikelihood):
			inferenceColumnLikelihoodZero = 0
			inferenceColumnLikelihoodOne = 1
			inferenceColumnLikelihoodEpochField = 0
			inferenceColumnLikelihoodWeight = 0.5
			inferenceColumnLikelihoodInvalidState = "Column likelihood requires consecutive observed-source positions and valid column evidence"
			inferenceColumnLikelihoodInvalidEvidence = "Column likelihood evidence must be finite and non-negative"
			inferenceColumnLikelihoodInvalidWeight = "Column likelihood weight must be finite and within [0, 1]"
			inferenceColumnLikelihoodConfigurationLabel = "inferenceColumnLikelihood:"
			inferenceColumnLikelihoodWeightLabel = "inferenceColumnLikelihoodWeight:"
		if(inferenceLikelihoodCalibration):
			if(not inferenceContextLikelihood):
				raise RuntimeError(inferenceLikelihoodCalibrationInvalidConfiguration)
			if(type(inferenceLikelihoodCalibrationExponent) not in (int, float) or not math.isfinite(inferenceLikelihoodCalibrationExponent) or not inferenceLikelihoodCalibrationMinimumExponent < inferenceLikelihoodCalibrationExponent <= inferenceLikelihoodCalibrationMaximumExponent):
				raise ValueError(inferenceLikelihoodCalibrationInvalidExponent)
		if(inferenceColumnLikelihood):
			if(not inferenceContextLikelihood or not useSANIfeaturesAndColumns or arrayNumberOfSegmentsColumnType <= inferenceColumnLikelihoodZero or (multipleDendriticBranches and not useTargetRoutedBranches and not (useContextRoutedBranches and contextRoutedBranchesShared))):
				raise RuntimeError(inferenceColumnLikelihoodInvalidConfiguration)
			if(type(inferenceColumnLikelihoodWeight) not in (int, float) or not math.isfinite(inferenceColumnLikelihoodWeight) or not inferenceColumnLikelihoodZero <= inferenceColumnLikelihoodWeight <= inferenceColumnLikelihoodOne):
				raise ValueError(inferenceColumnLikelihoodInvalidWeight)
	else:
		inferenceColumnLikelihood = False
		inferenceLikelihoodCalibration = False
else:
	inferenceColumnLikelihood = False
	inferenceLikelihoodCalibration = False
	
if(inferenceUpgradeBindUntrainedSource):
	# The next observed input can be in a different column from the previously selected copy.
	patchInferenceUseNextTokenTargets = True
elif(inferenceColumnConstraintsAllowExternalPrimeConceptTransitions):
	patchInferenceUseNextTokenTargets = False	#not required
else:
	patchInferenceUseNextTokenTargets = False	#optional	#orig: False	#teacher-forced propagation uses the exact target neuron without prediction-only column constraints
patchInferenceUseNextTokenTargetsMinimumIndex = 0
patchInferenceUseNextTokenTargetsInvalidTarget = "patchInferenceUseNextTokenTargets requires target column and feature indices within the database dimensions"
if(useDefaultsV2):
	inferenceColumnConstraintsAllowExternalPrimeConceptTransitionsBeamCandiateFilteringPatch = True	#default: True #orig: False
	inferenceConstraintAllowsNodeDelimiterFilteringPermitValidSameColumnContinuationsPatch = True	#default: True #orig: False

	#First LIF performance review options;.
	inferenceReviewPatch1FilterCandidatesBeforeTopK = False	#default: False	 #tentative
	inferenceReviewPatch2PreserveSelfTransitions = False	#default: False	#tentative
	inferenceReviewPatch3SeedBurstIndependence = False	#default: False	#reserved: issue 3 explicitly excluded from this review
	inferenceReviewPatch4ColumnTerminalEligibility = False	#default: False
	inferenceReviewPatch5BinaryTreeSomaProjection = True	#default: True	#5000-sequence tree eval: training +0.008413; test +0.000188
	inferenceReviewPatch6ProbabilityCandidateExclusions = False	#withdrawn: prediction-driven BPB is explicitly unsupported
	inferenceReviewPatch7AuxiliaryDirectSegment = True	#default: True	#small test gain (+0.001667), training decrease (-0.000360)
	inferenceReviewPatch8ReuseObservedColumns = True	#default: True
	inferenceReviewPatch9LocalSourceActivation = True	#default: True
	inferenceReviewPatch10LinearNeuronReset = True	#default: True
	
	inferenceReviewPatchSparseCoordinateDimension = 0
	inferenceReviewPatchSparseEntryDimension = 1
	inferenceReviewPatchVectorDimension = 0
	inferenceReviewPatchInvalidTreeProjection = "LIF review tree projection requires binary-tree hybrid segments"
	inferenceReviewPatchResetDisabled = "LIF review reset requires patch 2 or patch 10"
	inferenceReviewPatchInvalidDirectSegment = " error: direct segment index out of range"
	inferenceReviewPatchInvalidResetState = "LIF review reset requires a valid sparse activation tensor and an in-range neuron"
	inferenceReviewPatchInvalidResetSegments = "LIF review last-column reset requires column segments"
	inferenceReviewPatchInvalidCandidateLimit = "LIF review candidate limit must be a positive integer"

	inferenceReviewPatch6WithdrawnReason = "Review finding 6 was withdrawn: BPB explicitly requires teacher-forced inference; keep inferenceReviewPatch6ProbabilityCandidateExclusions=False"
	if(inferenceReviewPatch6ProbabilityCandidateExclusions):
		raise RuntimeError(inferenceReviewPatch6WithdrawnReason)

	#Second LIF performance review options; 
	inferenceReviewPatch11ProspectiveColumnScoring = True	#default: True #5000/20000-sequence train accuracy: +0.008265/+0.017822; test: +0.000250/-0.000229
	if(predictionEnsureConnectedToPreviousPrediction):	#enforceDirectConnections
		inferenceReviewPatch12RetainContextWithoutOutgoingSource = False
	else:
		inferenceReviewPatch12RetainContextWithoutOutgoingSource = True	#5000/20000-sequence test accuracy: +0.012984/+0.014818; retain arriving context only for an empty source connectivity lookup	#allows predictions from other neurons when the current source has no outgoing connections, bypassing the direct-connection requirement from that source	#this improves test-set accuracy but enables hallicination	
	inferenceReviewPatchInvalidProspectiveColumn = "LIF prospective column scoring requires an in-range integer selected column"

	#Third LIF performance review options;
	if(predictionEnsureConnectedToPreviousPrediction):	#enforceDirectConnections
		inferenceReviewPatch13poolTransitionsFromSimilarFeatures = False
	else:
		inferenceReviewPatch13poolTransitionsFromSimilarFeatures = True	 #pool immediate trained transitions by token identity when the source has no outgoing connections; permits continuations learned in other columns	#this improves test-set accuracy but enables hallicination
	if(predictionEnsureConnectedToPreviousPredictionStrict):
		inferencePoolObservedTokenOnAbstention = False
	else:
		inferencePoolObservedTokenOnAbstention = False	#default: False	#orig: False	#opt-in: after final selection abstains, pool immediate trained strengths across cells emitting the last observed token
	if(inferencePoolObservedTokenOnAbstention):
		inferencePoolObservedTokenPreviousOffset = 1
		inferencePoolObservedTokenInvalidToken = "Pooling on abstention requires a nonempty observed token"
		inferencePoolObservedTokenConfigurationLabel = "inferencePoolObservedTokenOnAbstention:"
		inferencePoolObservedTokenInvalidConfiguration = "Pooling on abstention requires frozen LIF inference with BPB disabled"
		if(not inferenceLeakyIntegrateAndFire or useTrainDuringInference or inferenceTrainFirstSequences or printInferenceTop1AccuracyBitsPerByte):
			raise ValueError(inferencePoolObservedTokenInvalidConfiguration)
	if(inferenceReviewPatch13poolTransitionsFromSimilarFeatures or inferencePoolObservedTokenOnAbstention):
		inferenceReviewPatch13ConnectivityRank = 1
		inferenceReviewPatch13ConnectionTensorRank = 5
		inferenceReviewPatch13PropertyDimension = 0
		inferenceReviewPatch13BranchDimension = 1
		inferenceReviewPatch13SegmentDimension = 2
		inferenceReviewPatch13ColumnDimension = 3
		inferenceReviewPatch13FeatureDimension = 4
		inferenceReviewPatch13MinimumStrength = 0.0
		inferenceReviewPatch13SourceIndexTypeCode = "q"
		inferenceReviewPatch13PoolDevice = pt.device("cpu")
		inferenceReviewPatch13InvalidConfiguration = "Patch 13 requires static LIF inference, single-step selection, and BPB disabled; train-during-inference and missing-feature proxy inference are unsupported"
		inferenceReviewPatch13InvalidDatabase = "Patch 13 requires an inference database with valid token dictionaries and connection storage"
		inferenceReviewPatch13InvalidNeuron = "Patch 13 requires in-range integer column and feature indices"
		inferenceReviewPatch13InvalidConnections = "Patch 13 requires sparse source connections with matching property, branch and segment dimensions, valid target dimensions, and finite non-negative direct strengths"
		inferenceReviewPatch13InvalidConnectivity = "Patch 13 requires a one-dimensional source connectivity lookup"
		inferenceReviewPatch13InvalidSequenceIndex = "Patch 13 requires a non-negative integer sequence word index"
		
	#Fourth LIF performance review option;
	inferenceReviewPatch14NormaliseConnectionInputs = True	#default: True #normalise each exact source neuron's outgoing weights per target segment; preserves direct connectivity
	if(trainDendriticBranchesPredictionErrorCorrection):
		inferenceReviewPatch14NormaliseConnectionInputs = False	#corrective strengths are prediction weights; normalising other outgoing weights would change the local learning rule
	inferenceReviewPatch14InvalidConfiguration = "Patch 14 requires the option enabled with LIF and finite positive reference strength and column input gain"
	if(inferenceReviewPatch14NormaliseConnectionInputs):
		inferenceReviewPatch14ReferenceStrength = 5.0	#maximum normalised outgoing strength per source/segment before column gain
		inferenceReviewPatch14ColumnInputGain = 0.5	#column segments have maximum input strength 2.5; feature segments and the soma retain 5.0
		inferenceReviewPatch14MinimumStrength = 0.0
		inferenceReviewPatch14VectorDimension = 0
		inferenceReviewPatch14EntryDimension = 1
		inferenceReviewPatch14MaximumReduction = "amax"
		inferenceReviewPatch14InvalidConnections = "Patch 14 requires sparse floating-point source strengths with valid branch/segment/target coordinates and finite non-negative values"
		inferenceReviewPatch14InvalidNormalisedStrength = "Patch 14 normalised strengths must be finite and preserve positive connections"
		if(not inferenceLeakyIntegrateAndFire):
			raise RuntimeError(inferenceReviewPatch14InvalidConfiguration)
		for inferenceReviewPatch14Scale in (inferenceReviewPatch14ReferenceStrength, inferenceReviewPatch14ColumnInputGain):
			if(not isinstance(inferenceReviewPatch14Scale, (int, float)) or isinstance(inferenceReviewPatch14Scale, bool) or not math.isfinite(inferenceReviewPatch14Scale) or inferenceReviewPatch14Scale <= inferenceReviewPatch14MinimumStrength):
				raise RuntimeError(inferenceReviewPatch14InvalidConfiguration)

	#Optional concave response to existing normalized synaptic strengths.
	if(inferenceContextLikelihood):
		inferenceSynapticResponsePower = False	#default: False	#orig: False
	else:
		inferenceSynapticResponsePower = False
	inferenceSynapticResponseExponent = 0.5
	if(inferenceSynapticResponsePower):
		inferenceSynapticResponseRetainFrequencies = True	#retain immutable trained frequencies for wider candidate sets; at 1.6M the complete frequency tensors occupy about 1 GB
	else:
		inferenceSynapticResponseRetainFrequencies = False
	inferenceSynapticResponseMinimumExponent = 0.0
	inferenceSynapticResponseMaximumExponent = 1.0
	inferenceSynapticResponseInvalidConfiguration = "Synaptic response power requires static context-likelihood LIF inference and normalized source inputs"
	inferenceSynapticResponseInvalidExponent = "Synaptic response exponent must be a finite number within (0, 1]"
	inferenceSynapticResponseConfigurationLabel = "inferenceSynapticResponsePower:"
	inferenceSynapticResponseExponentLabel = "inferenceSynapticResponseExponent:"
	if(inferenceSynapticResponsePower):
		if(not inferenceContextLikelihood or not inferenceReviewPatch14NormaliseConnectionInputs):
			raise RuntimeError(inferenceSynapticResponseInvalidConfiguration)
		if(type(inferenceSynapticResponseExponent) not in (int, float) or not math.isfinite(inferenceSynapticResponseExponent) or not inferenceSynapticResponseMinimumExponent < inferenceSynapticResponseExponent <= inferenceSynapticResponseMaximumExponent):
			raise ValueError(inferenceSynapticResponseInvalidExponent)

	#Fifth LIF performance review option;
	inferenceReviewPatch15boundedPrior = False	#default: False #master switch for patch 15: column-scoring computation optimisation and bounded token-transition prior
	if(inferenceReviewPatch15boundedPrior):
		inferenceReviewPatch15OptimiseColumnSelection = True	#computation optimisation: avoid copying unused segments; retain the original floating-point reduction order by default for trees	#speeds up prospective column scoring by computing only the required soma and terminal-column signals, avoiding full activation-tensor copying and propagation while preserving the scoring calculation.
		if(inferenceReviewPatch15OptimiseColumnSelection):
			inferenceLIFOptimiseColumnSelectionStep = 1
			inferenceLIFOptimiseColumnSelectionRoundingMode = "floor"
			inferenceLIFOptimiseColumnSelectionInvalidState = "LIF terminal projection requires a valid non-negative sparse LIF state, column segments, and an in-range selected column"
		#The prior needs LIF soma/direct-transition evidence and strict candidate connectivity; benchmark settings are not dependencies.
		#The current loader caches frozen weights; beam hypotheses and proxies for different source tokens need separate source tracking.
		inferenceReviewPatch15TokenTransitionPrior = True	#The bounded prior multiplies each directly connected, firing-eligible candidates LIF activation by a factor between 0.5 and 1.0 derived from learned token-transition strengths, favouring well-supported transitions while preserving any LIF winner whose activation exceeds twice that of every competitor.
		if(inferenceReviewPatch15TokenTransitionPrior):
			inferenceLIFTokenPriorExponent = 0.25
			inferenceLIFTokenPriorMinimumGain = 0.5
			inferenceLIFTokenPriorMaximumGain = 1.0
			inferenceLIFTokenPriorMinimumStrength = 0.0
			inferenceLIFTokenPriorMaximumExponent = 1.0
			inferenceLIFTokenPriorSingleCandidateCount = 1
			inferenceLIFTokenPriorCandidateRank = 1
			inferenceLIFTokenPriorConnectionRank = 5
			inferenceLIFTokenPriorEntryDimension = 1
			inferenceLIFTokenPriorPropertyDimension = 0
			inferenceLIFTokenPriorBranchDimension = 1
			inferenceLIFTokenPriorSegmentDimension = 2
			inferenceLIFTokenPriorColumnDimension = 3
			inferenceLIFTokenPriorFeatureDimension = 4
			inferenceLIFTokenPriorSourceIndexTypeCode = "Q"
			inferenceLIFTokenPriorLoadDevice = "cpu"
			inferenceLIFTokenPriorInvalidConfiguration = "LIF token priors require LIF with strict previous-prediction connectivity and direct SANI connections, no beam search, no global-feature missing-source proxies or similar-token auxiliary propagation, no training within the inference database, a finite exponent within (0, 1], and a minimum gain within [0, 1]"
			inferenceLIFTokenPriorInvalidDatabase = "LIF token priors require an initialised inference database and source neuron"
			inferenceLIFTokenPriorInvalidNeuron = "LIF token prior neuron indices must be in-range integers"
			inferenceLIFTokenPriorInvalidCandidates = "LIF token priors require matching candidate vectors with finite positive activations"
			inferenceLIFTokenPriorInvalidConnections = "LIF token priors require valid sparse trained source connections with finite non-negative direct strengths"
			inferenceLIFTokenPriorMissingEvidence = "A directly connected LIF candidate must have positive trained token-transition evidence"
		if(inferenceReviewPatch15OptimiseColumnSelection):
			if(not(inferenceLeakyIntegrateAndFire and inferenceReviewPatch11ProspectiveColumnScoring and not multipleDendriticBranchesBinaryTree)):
				raise RuntimeError(inferenceLIFOptimiseColumnSelectionInvalidState)
		if(inferenceReviewPatch15TokenTransitionPrior):
			if(not inferenceLeakyIntegrateAndFire or not predictionEnsureConnectedToPreviousPrediction or not enforceDirectConnectionsSANI or inferenceBeamSearch or (inferenceInferMissingFeatures and inferenceInferMissingFeaturesUpdate10UseGlobalFeaturePredictions) or (auxiliaryNeurons and auxiliaryNeuronsSimilar) or useTrainDuringInference or inferenceTrainFirstSequences or not isinstance(inferenceLIFTokenPriorExponent, (int, float)) or isinstance(inferenceLIFTokenPriorExponent, bool) or not math.isfinite(inferenceLIFTokenPriorExponent) or inferenceLIFTokenPriorExponent <= inferenceLIFTokenPriorMinimumStrength or inferenceLIFTokenPriorExponent > inferenceLIFTokenPriorMaximumExponent or not isinstance(inferenceLIFTokenPriorMinimumGain, (int, float)) or isinstance(inferenceLIFTokenPriorMinimumGain, bool) or not math.isfinite(inferenceLIFTokenPriorMinimumGain) or inferenceLIFTokenPriorMinimumGain < inferenceLIFTokenPriorMinimumStrength or inferenceLIFTokenPriorMinimumGain > inferenceLIFTokenPriorMaximumGain):
				raise RuntimeError(inferenceLIFTokenPriorInvalidConfiguration)
	else:
		inferenceReviewPatch15OptimiseColumnSelection = False
		inferenceReviewPatch15TokenTransitionPrior = False

	#Sixth LIF performance review option;
	if(predictionEnsureConnectedToPreviousPrediction):
		inferenceReviewPatch16TokenAggregation = False	#default: False	#optional (technically independent of predictionEnsureConnectedToPreviousPrediction)
	else:
		if(useBenchmarkDefaultsEvalTestSet):
			inferenceReviewPatch16TokenAggregation = True	#default: True #sum eligible neuron scores by output token, then retain the strongest neuron for the winning token
		else:
			inferenceReviewPatch16TokenAggregation = False
	if(inferenceContextLikelihood):
		inferenceReviewPatch16TokenAggregation = True
	if(inferenceReviewPatch16TokenAggregation):
		inferenceLIFTokenAggregationVectorDimension = 0
		inferenceLIFTokenAggregationCandidateRank = 1
		inferenceLIFTokenAggregationSelectionCount = 1
		inferenceLIFTokenAggregationMinimumActivation = 0.0
		inferenceLIFTokenAggregationExcludedActivation = -1.0
		inferenceLIFTokenAggregationRequiredSANICondition = "enforceLastSegmentMustBeActive"
		inferenceLIFTokenAggregationConfigurationLabel = "inferenceReviewPatch16TokenAggregation:"
		inferenceLIFTokenAggregationInvalidConfiguration = "Patch 16 requires LIF single-step inference with current-step direct SANI eligibility; indirect mode also requires patches 12 and 13 to identify and preserve empty-source selection"
		inferenceLIFTokenAggregationInvalidCandidateLimit = "Patch 16 requires an integer candidate limit of exactly one"
		inferenceLIFTokenAggregationInvalidDatabase = "Patch 16 requires an inference database with valid column and feature dictionaries"
		inferenceLIFTokenAggregationInvalidCandidates = "Patch 16 requires matching candidate vectors with in-range integer neuron indices and finite positive activations"
		inferenceLIFTokenAggregationInvalidToken = "Patch 16 requires each prime concept token to have a valid feature dictionary index"
		inferenceLIFTokenAggregationInvalidTotals = "Patch 16 token activation totals must remain finite and positive"
		if(useInference):
			if(not inferenceLeakyIntegrateAndFire or not enforceDirectConnectionsSANI or (inferenceBeamSearch and not inferenceBeamSearchLikelihood) or algorithmMatrixSANIenforceRequirement != inferenceLIFTokenAggregationRequiredSANICondition or (not predictionEnsureConnectedToPreviousPrediction and not (inferenceReviewPatch12RetainContextWithoutOutgoingSource and inferenceReviewPatch13poolTransitionsFromSimilarFeatures))):
				raise RuntimeError(inferenceLIFTokenAggregationInvalidConfiguration)
else:
	inferenceColumnConstraintsAllowExternalPrimeConceptTransitionsBeamCandiateFilteringPatch = False
	inferenceConstraintAllowsNodeDelimiterFilteringPermitValidSameColumnContinuationsPatch = False
	inferenceReviewPatch1FilterCandidatesBeforeTopK = False
	inferenceReviewPatch2PreserveSelfTransitions = False
	inferenceReviewPatch3SeedBurstIndependence = False	#reserved: issue 3 explicitly excluded from this review
	inferenceReviewPatch4ColumnTerminalEligibility = False
	inferenceReviewPatch5BinaryTreeSomaProjection = False
	inferenceReviewPatch6ProbabilityCandidateExclusions = False	#withdrawn: prediction-driven BPB is explicitly unsupported
	inferenceReviewPatch7AuxiliaryDirectSegment = False
	inferenceReviewPatch8ReuseObservedColumns = False
	inferenceReviewPatch9LocalSourceActivation = False
	inferenceReviewPatch10LinearNeuronReset = False
	inferenceReviewPatch11ProspectiveColumnScoring = False
	inferenceReviewPatch12RetainContextWithoutOutgoingSource = False
	inferenceReviewPatch13poolTransitionsFromSimilarFeatures = False
	inferencePoolObservedTokenOnAbstention = False
	inferenceReviewPatch14NormaliseConnectionInputs = False
	inferenceSynapticResponsePower = False
	inferenceSynapticResponseRetainFrequencies = False
	inferenceReviewPatch15boundedPrior = False
	inferenceReviewPatch15OptimiseColumnSelection = False
	inferenceReviewPatch15TokenTransitionPrior = False
	inferenceReviewPatch16TokenAggregation = False



#precondition checks:
if(inferenceUpgradeBindUntrainedSource):
	upgradeInvalidNativeInference = "Source binding requires calibrated, single-branch, teacher-forced NLP inference without beam search or lag-specific training."
	if(not inferenceUpgradeCalibratedVotes or not inferenceContextLikelihood or inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or multipleDendriticBranches or inferenceBeamSearch or trainUpgradeLearnEightLagInputs):
		raise RuntimeError(upgradeInvalidNativeInference)
inferenceGradedSomaInvalidConfiguration = "Graded soma activation requires single-branch NLP LIF inference without beam search or lag-specific training."
if(inferenceUpgradeGradedSoma):
	if(not useModalityNLP or not inferenceLeakyIntegrateAndFire or multipleDendriticBranches or inferenceBeamSearch or trainUpgradeLearnEightLagInputs):
		raise RuntimeError(inferenceGradedSomaInvalidConfiguration)
	inferenceGradedSomaMinimumActivation = 0.0
	inferenceGradedSomaThresholdSquared = inferenceLeakyIntegrateAndFireSomaActivationThreshold ** 2
	inferenceGradedSomaInvalidActivation = "Graded soma weights require finite positive soma activations."
if(inferenceContextLikelihood):
	if(inferenceReviewPatch15TokenTransitionPrior or not inferenceReviewPatch16TokenAggregation):
		raise RuntimeError(inferenceContextLikelihoodInvalidConfiguration)
	if(inferenceBeamSearchLikelihood):
		if(not inferenceColumnLikelihood or not predictionEnsureConnectedToPreviousPredictionStrict or inferenceUseNeuronFeaturePropertiesTime or inferenceInferMissingFeatures or not inferenceBurstAllPredictionsOrTargetsInSequence):
			raise RuntimeError(inferenceBeamSearchInvalidConfiguration)

if(inferenceInferMissingFeaturesSemanticAdaptiveSupplement):
	if(inferenceBeamSearch or multipleDendriticBranches):
		raise RuntimeError(inferenceSemanticSourceEvidenceInvalidConfiguration)

if(trainContinuouslyPruneLowConnections):
	if(not useModalityNLP or not arrayIndexPropertiesEfficient or not arrayIndexPropertiesStrength or arrayNumberOfPropertiesTrain != trainPruneLowConnectionsOne or multipleDendriticBranches or useTrainDuringInference or inferenceTrainFirstSequences or auxiliaryNeurons):
		raise RuntimeError(trainPruneLowConnectionsInvalidConfiguration)
	if(executionMode != "inference" and not useDrawNetworkIndependently):
		if(deviceDatabase.type != trainPruneLowConnectionsCPU or optimiseTrainConnectionOverlay):
			raise RuntimeError(trainPruneLowConnectionsInvalidConfiguration)
		if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and (not useSaveData or debugDisableDatabaseFileWrite or debugLimitFeatures)):
			raise RuntimeError(trainPruneLowConnectionsInvalidDiskConfiguration)
	if(not inferenceLeakyIntegrateAndFire or not useSANI or not useSANIfeaturesAndColumns or not useSANIfeaturesAndColumnsInternal or not enforceDirectConnectionsSANI or not predictionEnsureConnectedToPreviousPredictionStrict or arrayNumberOfFeaturesPerFeatureTypeSegment != trainPruneLowConnectionsOne or trainConnectionsAllowSelfTransitions or SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens):
		raise RuntimeError(trainPruneLowConnectionsInvalidConfiguration)
	if(not trainConnectionStrengthNormaliseWrtContextLength or trainConnectionStrengthIncreaseColumnInternal or trainConnectionStrengthPOSdependence or trainConnectionStrengthLimitMax or trainConnectionStrengthLimitTanh):
		raise RuntimeError(trainPruneLowConnectionsInvalidConfiguration)
	trainPruneLowConnectionsImmediateStrength = trainConnectionStrengthProximityScale / (trainPruneLowConnectionsOne + trainConnectionStrengthProximityDistanceOffset) ** trainConnectionStrengthProximityExponent

if(useGPUstockSparseTensorDriver and executionMode == "train"):
	if(not optimisationStoreDatabaseResidentCoordinatesAsInt32 or not optimiseTrainSequenceBatch or not optimiseTrainFusedSequenceUpdates or not optimiseTrainDeferredSourcePreparation or optimisationUseCUDAObservedColumnUpdateKernel):
		raise RuntimeError(stockSparseInvalidBatch)
if(optimiseTrainSequenceBatch):
	if(executionMode != trainSequenceBatchExecutionMode or not useModalityNLP or not useDedicatedConceptListsSubword or not useDedicatedFeatureListsSubword or not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam or storeDatabaseGlobalFeatureNeuronsInRam or not trainStoreFeatureMapsGlobally or not arrayIndexPropertiesEfficient or not arrayIndexPropertiesStrength or arrayNumberOfPropertiesTrain != trainSequenceBatchOne or arrayType != pt.float32):
		raise RuntimeError(trainSequenceBatchInvalidConfiguration)
	if(not optimiseTrainParallelisation1 or not optimiseTrainParallelisation2a or not optimiseTrainParallelisation2b or not optimiseTrainParallelisation2e or not optimiseTrainParallelisation3c or not trainSparseConnectionsTensor or not trainSparseNeuronsTensor or not trainSequenceObservedColumnsUseSequenceFeaturesOnly or not trainSequenceObservedColumnsMatchSequenceWords):
		raise RuntimeError(trainSequenceBatchInvalidConfiguration)
	if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
		if(deviceDatabase.type != trainSequenceBatchDeviceType or deviceSparse.type != trainSequenceBatchDeviceType or deviceDense.type != trainSequenceBatchDeviceType or optimiseTrainConnectionOverlay or multipleDendriticBranches or trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or auxiliaryNeurons or useTrainDuringInference or drawNetworkDuringTrain or debugReloadGlobalFeatureNeuronsEverySequence):
			raise RuntimeError(trainSequenceBatchInvalidConfiguration)
	else:
		if(deviceDatabase.type != trainSequenceBatchDeviceType or deviceSparse.type != trainSequenceBatchDeviceType or deviceDense.type != trainSequenceBatchDeviceType or optimisationStoreDatabaseResidentCoordinatesAsInt32 or optimiseTrainConnectionOverlay or multipleDendriticBranches or trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or auxiliaryNeurons or useTrainDuringInference or drawNetworkDuringTrain or debugReloadGlobalFeatureNeuronsEverySequence):
			raise RuntimeError(trainSequenceBatchInvalidConfiguration)
	for trainSequenceBatchLimit in (trainSequenceBatchSize, trainSequenceBatchMaxPendingEntries, trainSequenceBatchGrainSize):
		if(type(trainSequenceBatchLimit) is not int or trainSequenceBatchLimit < trainSequenceBatchOne):
			raise ValueError(trainSequenceBatchInvalidLimit)

if(optimiseTrainFusedSequenceUpdates):
	if(not useSANI or not useSANIfeaturesAndColumns or not useSANIfeaturesAndColumnsInternal or arrayNumberOfSegmentsColumnType < trainSequenceBatchOne or arrayNumberOfSegmentsFeatureType < trainSequenceBatchOne or trainConnectionStrengthIncreaseColumnInternal or trainConnectionStrengthPOSdependence or trainConnectionStrengthLimitMax or trainConnectionStrengthLimitTanh or SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens or SANIcolumnsLinkFirstSegmentToAllPriorTrainSeqTokens or not conceptColumnsDelimitByPOS):
		raise RuntimeError(trainOptimisationsInvalidConfiguration)
if(optimiseTrainConceptMetadata):
	if(not usePOS or not conceptColumnsDelimitByPOS or not tokeniserSubword or not useDedicatedFeatureListsSubword or not detectReferenceSetDelimitersBetweenNouns or debugTerminateOnConceptColumnsDelimitByPOSwarning or debugTerminateOnConceptColumnsDelimitByPOSerror):
		raise RuntimeError(trainOptimisationsInvalidConfiguration)
if(optimiseTrainDeferredSourcePreparation):
	if(not optimiseTrainFusedSequenceUpdates or optimisationArrayIndexPropertiesEfficientSerialConnections):
		raise RuntimeError(trainOptimisationsInvalidConfiguration)
if(optimiseTrainPreparationWorkers or optimiseTrainCommitThreads or optimiseTrainLightweightWorkers or optimiseTrainWorkerExit):
	if(not optimiseTrainParallelisation3b):
		raise RuntimeError(trainOptimisationsInvalidConfiguration)
if(optimiseTrainLightweightWorkers):
	if(sentencePredictions or useDrawNetworkIndependently or not spacyPipelineOptimisations or not spacyPipelineSingleParse or not spacyPipelineMinimalComponents or spacyPipelineBatchSequences or spacyPipelineLightweightSentenceSegmentation):
		raise RuntimeError(trainOptimisationsInvalidConfiguration)

if(useContextRoutedBranches):
	if(not useModalityNLP or not useDefaultsV2 or not inferenceLeakyIntegrateAndFire or not tokeniserSubword or not useDedicatedFeatureListsSubword or not useDedicatedConceptListsSubword or not trainSequenceObservedColumnsMatchSequenceWords or not trainSequenceObservedColumnsUseSequenceFeaturesOnly or multipleDendriticBranchesBinaryTree or trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or useTrainDuringInference or inferenceTrainFirstSequences or auxiliaryNeurons or (inferenceContextLikelihood and not contextRoutedBranchesShared) or inferenceBeamSearch or useGPUdense or useGPUsparse or inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or not trainSparseConnectionsTensor or trainConnectionsAllowSelfTransitions or inferenceReviewPatch15TokenTransitionPrior or executionMode not in contextRoutedBranchesModes or numberEpochs != contextRoutedBranchesOne):
		raise RuntimeError(contextRoutedBranchesInvalidConfiguration)
	if(type(contextRoutedBranchesNumber) is not int or contextRoutedBranchesNumber <= contextRoutedBranchesOne or type(contextRoutedBranchesLength) is not int or not contextRoutedBranchesOne <= contextRoutedBranchesLength <= contextRoutedBranchesMaximumLength or type(contextRoutedBranchesGain) not in (int, float) or not math.isfinite(contextRoutedBranchesGain) or contextRoutedBranchesGain < contextRoutedBranchesZero):
		raise ValueError(contextRoutedBranchesInvalidConfiguration)
	if(contextRoutedBranchesShared and not inferenceContextRoutedBranchesGating):
		raise RuntimeError(contextRoutedBranchesInvalidConfiguration)
	if(not useSANIfeaturesAndColumns or algorithmMatrixSANIenforceRequirement != contextRoutedBranchesRequiredSANI):
		raise RuntimeError(contextRoutedBranchesInvalidConfiguration)
	if(inferenceContextRoutedBranchesCounts and executionMode == contextRoutedBranchesInferenceMode):
		if(not contextRoutedBranchesShared or not inferenceContextLikelihood or contextRoutedBranchesGain != contextRoutedBranchesZero or inferenceInferMissingFeatures):
			raise RuntimeError(contextRoutedBranchesInvalidConfiguration)
		if(type(contextRoutedBranchesSmoothing) not in (int, float) or not math.isfinite(contextRoutedBranchesSmoothing) or contextRoutedBranchesSmoothing <= contextRoutedBranchesZero):
			raise ValueError(contextRoutedBranchesInvalidConfiguration)


if(useTargetRoutedBranches):
	if(not useModalityNLP or not useDefaultsV2 or not inferenceLeakyIntegrateAndFire or not tokeniserSubword or not useDedicatedFeatureListsSubword or not useDedicatedConceptListsSubword or not trainSequenceObservedColumnsMatchSequenceWords or not trainSequenceObservedColumnsUseSequenceFeaturesOnly or multipleDendriticBranchesBinaryTree or trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or useTrainDuringInference or inferenceTrainFirstSequences or auxiliaryNeurons or inferenceBeamSearch or useGPUdense or useGPUsparse or inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or not trainSparseConnectionsTensor or trainConnectionsAllowSelfTransitions or printInferenceTop1AccuracyBitsPerByte or inferenceReviewPatch15TokenTransitionPrior or executionMode not in targetRoutedBranchesModes or numberEpochs != targetRoutedBranchesOne or trainSetStartOffsetSequences != targetRoutedBranchesZero):
		raise RuntimeError(targetRoutedBranchesInvalidConfiguration)
	if(type(targetRoutedBranchesNumber) is not int or targetRoutedBranchesNumber <= targetRoutedBranchesOne):
		raise ValueError(targetRoutedBranchesInvalidConfiguration)

if(trainDendriticBranchesPredictionErrorCorrection):
	#Calibrate frozen readout to learned strengths; retain the training threshold and transport used by the 10k runs.
	if(executionMode == dendriticCorrectionInferenceMode):
		inferenceLeakyIntegrateAndFireSomaActivationThreshold = 0.001
		inferenceDecrementActivationsSomaPerPredictedToken = 0.5
		inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn = 0.5
	#Teacher forcing must continue through absent candidates so the next supervised target can be learned.
	patchInferenceUseNextTokenTargets = True
	#Repeated tokens require a causal self edge and resetting the source before, rather than after, its new input.
	trainConnectionsAllowSelfTransitions = True
	inferenceReviewPatch2PreserveSelfTransitions = True
	if(not useTrainDuringInference or executionMode not in (dendriticCorrectionTrainMode, dendriticCorrectionInferenceMode) or not useModalityNLP or not inferenceLeakyIntegrateAndFire or not multipleDendriticBranches or multipleDendriticBranchesNumber <= dendriticCorrectionOne or multipleDendriticBranchesBinaryTree or useContextRoutedBranches or useTargetRoutedBranches or trainSelectMostSimilarBranch or trainVerifyConnectionNonexistentAcrossBranches or inferenceTrainFirstSequences or inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or not inferenceBurstAllPredictionsOrTargetsInSequence or not inferenceSeedNetwork or numSeedTokens < dendriticCorrectionOne or algorithmMatrixSANIenforceRequirement != dendriticCorrectionRequiredSANI):
		raise RuntimeError(dendriticCorrectionInvalidConfiguration)
	if(inferenceBeamSearch or auxiliaryNeurons or inferenceInferMissingFeatures or inferenceContextLikelihood or inferenceColumnLikelihood or inferenceReviewPatch16TokenAggregation or inferenceReviewPatch15TokenTransitionPrior or inferenceReviewPatch13poolTransitionsFromSimilarFeatures or inferenceReviewPatch14NormaliseConnectionInputs or inferenceActivationFunction or inferenceConnectionsStrengthBoolean or inferenceConnectionStrengthPOSdependence or inferenceFeatureSegmentWeighting or inferenceUseNeuronFeaturePropertiesTime or inferenceDuringTrainAdjustSynapseStrength or predictionColumnsMustActivateConceptFeature or not inferenceStrengthLookupBypass):
		raise RuntimeError(dendriticCorrectionInvalidConfiguration)
	if(deviceDatabase.type != dendriticCorrectionCPU or deviceSparse.type != dendriticCorrectionCPU or deviceDense.type != dendriticCorrectionCPU or not storeDatabaseGlobalFeatureNeuronsInRam or arrayType != pt.float32 or arrayNumberOfPropertiesTrain != dendriticCorrectionOne or not arrayIndexPropertiesStrength or not tokeniserSubword or not useDedicatedConceptListsSubword or not useDedicatedFeatureListsSubword or not tokeniserSubwordColumnIdentificationByFirstNounToken or tokeniserSubwordColumnIdentificationByConsecutiveNounTokens or tokeniserSubwordColumnIdentificationByLemma or inferenceReportTokenAccuracyConstrainByColumn or trainConnectionStrengthLimitMax or trainConnectionStrengthLimitTanh or drawNetworkDuringTrain or drawNetworkDuringInference):
		raise RuntimeError(dendriticCorrectionInvalidConfiguration)
	for dendriticCorrectionParameter in (dendriticCorrectionLearningRate, dendriticCorrectionMargin, j1):
		if(type(dendriticCorrectionParameter) not in (int, float) or not math.isfinite(dendriticCorrectionParameter) or dendriticCorrectionParameter <= dendriticCorrectionZero):
			raise ValueError(dendriticCorrectionInvalidParameter)
	if((inferenceDecrementActivationsSoma and not inferenceDecrementActivationsSomaNonlinear) or (inferenceDecrementActivationsLastColumnSegment and not inferenceDecrementActivationsLastColumnSegmentNonlinear)):
		raise RuntimeError(dendriticCorrectionInvalidParameter)
	for dendriticCorrectionDecayRate in (inferenceDecrementActivationsSomaPerPredictedToken, inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn):
		if(type(dendriticCorrectionDecayRate) not in (int, float) or not math.isfinite(dendriticCorrectionDecayRate) or not dendriticCorrectionZero <= dendriticCorrectionDecayRate <= dendriticCorrectionOne):
			raise ValueError(dendriticCorrectionInvalidParameter)

#printConfiguration;
if(trainVerifyConnectionNonexistentAcrossBranchesUpgrades):
	if(not multipleDendriticBranches or not multipleDendriticBranchesRandom or multipleDendriticBranchesBinaryTree or useContextRoutedBranches or useTargetRoutedBranches or trainSelectMostSimilarBranch or useTrainDuringInference or auxiliaryNeurons or not useModalityNLP or not useDedicatedConceptListsSubword or not useDedicatedFeatureListsSubword or not trainSparseConnectionsTensor or not trainSparseNeuronsTensor or not trainSequenceObservedColumnsUseSequenceFeaturesOnly or not trainSequenceObservedColumnsMatchSequenceWords or optimiseTrainSequenceBatch or optimisationStoreDatabaseResidentCoordinatesAsInt32 or deviceDatabase.type != branchVerifyCPU or deviceSparse.type != branchVerifyCPU or deviceDense.type != branchVerifyCPU or arrayType != pt.float32 or arrayNumberOfPropertiesTrain != branchVerifyOne or not arrayIndexPropertiesStrength):
		raise RuntimeError(branchVerifyInvalidConfiguration)
	if(executionMode == branchVerifyTrainingMode and (not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam or storeDatabaseGlobalFeatureNeuronsInRam)):
		raise RuntimeError(branchVerifyInvalidConfiguration)

if(inferenceBeamSearchObservedSources):
	if(not inferenceBeamSearchLikelihood or not inferenceContextLikelihood or not inferenceColumnLikelihood or not tokeniserSubword or not useDedicatedConceptListsSubword or not useDedicatedFeatureListsSubword or inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures or multipleDendriticBranches or useTrainDuringInference or inferenceTrainFirstSequences):
		raise ValueError(inferenceBeamSearchObservedSourceInvalidConfiguration)
if(printConfiguration): 
	if(trainRandomSegmentConnectionLearning):
		print(f"{trainRandomSegmentConnectionLearning=}, {trainRandomSegmentConnectionLearningSparsity=}")
	if(trainDendriticBranchesPredictionErrorCorrection):
		print(dendriticCorrectionConfigurationLabel, trainDendriticBranchesPredictionErrorCorrection)
		print(dendriticCorrectionLearningRateLabel, dendriticCorrectionLearningRate)
		print(dendriticCorrectionMarginLabel, dendriticCorrectionMargin)
	if(inferenceBeamSearchLikelihood):
		for inferenceBeamSearchConfigurationName in inferenceBeamSearchConfigurationNames:
			print(inferenceBeamSearchConfigurationName + inferenceBeamSearchConfigurationLabelSuffix, globals()[inferenceBeamSearchConfigurationName])
	if(inferenceSynapticResponsePower):
		print(inferenceSynapticResponseConfigurationLabel, inferenceSynapticResponsePower)
		print(inferenceSynapticResponseExponentLabel, inferenceSynapticResponseExponent)
	if(inferenceFeatureSegmentWeighting):
		print("inferenceFeatureSegmentWeighting:", inferenceFeatureSegmentWeighting)
		print("inferenceFeatureSegmentWeight:", inferenceFeatureSegmentWeight)
	if(inferenceInferMissingFeaturesSemanticAdaptiveSupplement):
		print(inferenceSemanticSourceEvidenceConfigurationLabel, inferenceInferMissingFeaturesSemanticAdaptiveSupplement)
	if(inferenceContextLikelihood):
		print(inferenceContextLikelihoodConfigurationLabel, inferenceContextLikelihood)
		if(inferenceColumnLikelihood):
			print(inferenceColumnLikelihoodConfigurationLabel, inferenceColumnLikelihood)
			print(inferenceColumnLikelihoodWeightLabel, inferenceColumnLikelihoodWeight)
		if(inferenceLikelihoodCalibration):
			print(inferenceLikelihoodCalibrationConfigurationLabel, inferenceLikelihoodCalibration)
			print(inferenceLikelihoodCalibrationExponentLabel, inferenceLikelihoodCalibrationExponent)
	print("***** printConfiguration: ***** ")
	print("")
	print("#Modality selection;")
	print("modalityName:", modalityName)
	print("")
	print("#Execution mode selection;")
	print("useQuickExecution:", useQuickExecution)
	print("useBenchmark:", useBenchmark)
	print("useAutoresearch:", useAutoresearch)
	print("useDrawNetworkIndependently:", useDrawNetworkIndependently)
	#print("useDefault:", useDefault)
	print("executionMode:", executionMode)
	print("inferenceTrainFirstSequences:", inferenceTrainFirstSequences)
	print("")
	print("#Version settings;")
	print("useDefaultsV2:", useDefaultsV2)
	print("inferenceEvaluateTestSetTrainMaxSequences10M:", inferenceEvaluateTestSetTrainMaxSequences10M)
	print("useBenchmarkDefaultsEvalTestSetOptim:", useBenchmarkDefaultsEvalTestSetOptim)
	print("")
	print("#Primary Draw settings;")
	print("drawNetworkDuringTrain:", drawNetworkDuringTrain)
	print("drawNetworkDuringInference:", drawNetworkDuringInference)
	if(drawEfficient):
		print("")
		print("#Draw Network Independently;")
		print("drawEfficient:", drawEfficient)
		print("drawEfficientFormat3D:", drawEfficientFormat3D)
		if(drawEfficientFormat3D):
			print("drawEfficientFormat3Dprism:", drawEfficientFormat3Dprism)
		print("drawEfficientIntracolumnHorizontalOffset:", drawEfficientIntracolumnHorizontalOffset)
		if(drawEfficientIntracolumnHorizontalOffset):
			print("drawEfficientIntracolumnHorizontalOffsetWidth:", drawEfficientIntracolumnHorizontalOffsetWidth)
		print("drawEfficientGrid:", drawEfficientGrid)
		print("drawEfficientCompact:", drawEfficientCompact)
	print("")
	print("#Inference settings;")
	print("numSeedTokensInference:", numSeedTokensInference)
	if(useInference):
		print("inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures:", inferenceUseNextTokenPredictionsOrTargetsToActivateNextColumnFeatures)
		print("inferenceBurstAllPredictionsOrTargetsInSequence:", inferenceBurstAllPredictionsOrTargetsInSequence)
	print("useBenchmarkDefaultsEvalTestSet:", useBenchmarkDefaultsEvalTestSet)
	print("inferenceEvaluateTestSet:", inferenceEvaluateTestSet)
	print("inferenceLeakyIntegrateAndFire:", inferenceLeakyIntegrateAndFire)
	if(inferenceLeakyIntegrateAndFire):
		print("inferenceLeakyIntegrateAndFireSomaActivationThreshold:", inferenceLeakyIntegrateAndFireSomaActivationThreshold)
		if(inferencePoolObservedTokenOnAbstention):
			print(inferencePoolObservedTokenConfigurationLabel, inferencePoolObservedTokenOnAbstention)
		if(inferenceReviewPatch15OptimiseColumnSelection):
			print("inferenceReviewPatch15OptimiseColumnSelection:", inferenceReviewPatch15OptimiseColumnSelection)
		if(inferenceReviewPatch15TokenTransitionPrior):
			print("inferenceReviewPatch15TokenTransitionPrior:", inferenceReviewPatch15TokenTransitionPrior)
			print("inferenceLIFTokenPriorExponent:", inferenceLIFTokenPriorExponent)
			print("inferenceLIFTokenPriorMinimumGain:", inferenceLIFTokenPriorMinimumGain)
		if(inferenceReviewPatch16TokenAggregation):
			print(inferenceLIFTokenAggregationConfigurationLabel, inferenceReviewPatch16TokenAggregation)
		if(useInference):
			print("inferenceDecrementActivationsSomaPerPredictedToken:", inferenceDecrementActivationsSomaPerPredictedToken)
			print("inferenceDecrementActivationsLastColumnSegment:", inferenceDecrementActivationsLastColumnSegment)
			if(inferenceDecrementActivationsLastColumnSegment):
				print("inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn:", inferenceDecrementActivationsLastColumnSegmentPerPredictedColumn)
				print("inferenceDecrementActivationsLastColumnSegmentNonlinear:", inferenceDecrementActivationsLastColumnSegmentNonlinear)
	else:
		print("inferenceSegmentTiming:", inferenceSegmentTiming)
		if(inferenceSegmentTiming=="biased"):
			print("inferenceSegmentTimingMultipicativeBias:", inferenceSegmentTimingMultipicativeBias)
			if(inferenceSegmentTimingMultipicativeBias):
				print("inferenceSegmentTimingMultipicativeBiasFactor:", inferenceSegmentTimingMultipicativeBiasFactor)
		print("inferenceActivationsType:", inferenceActivationsType)
	if(inferenceMeasureAccuracyConceptColumnSpecific):
		print("inferenceMeasureAccuracyConceptColumnSpecific:", inferenceMeasureAccuracyConceptColumnSpecific)
	print("inferenceReportTokenAccuracyConstrainByColumn:", inferenceReportTokenAccuracyConstrainByColumn)
	print("inferenceReportGroundedAccuracy:", inferenceReportGroundedAccuracy)
	if(inferenceReportGroundedAccuracy):
		print("closedWorldGroundedDatasetGenerated:", closedWorldGroundedDatasetGenerated)
		print("inferenceReportGroundedRealisticNLPmetric:", inferenceReportGroundedRealisticNLPmetric)
		print("inferenceReportGroundedStrongerGroundedNLPmetric:", inferenceReportGroundedStrongerGroundedNLPmetric)
		print("inferenceReportGroundedAccuracyMod1_labelBalancedDataset:", inferenceReportGroundedAccuracyMod1_labelBalancedDataset)
		print("inferenceReportGroundedAccuracyMod2_majorityClassBaseline:", inferenceReportGroundedAccuracyMod2_majorityClassBaseline)
		print("inferenceReportGroundedAccuracyMod3_perLabelMetrics:", inferenceReportGroundedAccuracyMod3_perLabelMetrics)
	print("")
	print("#Dataset Type;")
	print("datasetType:", datasetType)
	print("")
	print("#Database;")
	print("databaseFolder:", databaseFolder)
	print("trainLoadExistingDatabase:", trainLoadExistingDatabase)
	print("trainMaxSequences:", trainMaxSequences)
	print("maxSequenceLength:", maxSequenceLength)
	print("numberEpochs:", numberEpochs)
	print("")
	print("#Multisentence predictions;")
	print("multisentencePredictions:", multisentencePredictions)
	print("numSentencesPerSequence:", numSentencesPerSequence)
	print("")
	print("#Dendritic branches;")
	print("multipleDendriticBranches:", multipleDendriticBranches)
	print("multipleDendriticBranchesNumber:", multipleDendriticBranchesNumber)
	print("multipleDendriticBranchesRandom:", multipleDendriticBranchesRandom)
	print("")
	print("#Dataset;")
	print("datasetName:", datasetName)
	if(not datasetType=="textfile"):
		print("datasetsLibrary4plus:", datasetsLibrary4plus)
		print("datasetCfg:", datasetCfg)
		print("useLocalDataset:", useLocalDataset)
		if(useLocalDataset):
			print("datasetFolder:", datasetFolder)
	print("")
	print("#RAM;")
	print("useGPUdense:", useGPUdense)
	print("useGPUsparse:", useGPUsparse)
	if(useGPUstockSparseTensorDriver):
		print("useGPUstockSparseTensorDriver:", useGPUstockSparseTensorDriver)
	if(useGPUcustomSparseTensorDriver or useGPUCPUhybridCustomSparseTensorDriver):
		print("useGPUcustomSparseTensorDriver:", useGPUcustomSparseTensorDriver)
		print("useGPUCPUhybridCustomSparseTensorDriver:", useGPUCPUhybridCustomSparseTensorDriver)
	print("useGPUfileio:", useGPUfileio)
	if(executionMode=="train" or executionMode=="trainAndInference" or executionMode=="trainDuringInference"):
		print("\ttrainSparseConnectionsTensor:", trainSparseConnectionsTensor)
		print("\ttrainSparseNeuronsTensor:", trainSparseNeuronsTensor)
	print("storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam:", storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam)
	if(storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
		print("\tuseGPUdatabase:", useGPUdatabase)
	print("storeDatabaseGlobalFeatureNeuronsInRam:", storeDatabaseGlobalFeatureNeuronsInRam)
	if(debugDisableDatabaseFileWrite):
		print("debugDisableDatabaseFileWrite:", debugDisableDatabaseFileWrite)
	#print("trainEndGenerateGlobalFeatureNeuronsTensor:", trainEndGenerateGlobalFeatureNeuronsTensor)
	#print("inferenceStartGenerateGlobalFeatureNeuronsTensor:", inferenceStartGenerateGlobalFeatureNeuronsTensor)
	print("")
	print("#Benchmarking;")
	print("useBenchmarkDefaults:", useBenchmarkDefaults)
	print("spacyPipelineOptimisations:", spacyPipelineOptimisations)
	print("")
	print("#Optimisations;")
	if(optimisationInferenceChunks):
		print(inferenceChunksOptionLabel, optimisationInferenceChunks)
		print(inferenceChunksSizeLabel, inferenceChunksSequenceCount)
	if(optimisationInferenceWorkers):
		print(inferenceWorkersOptionLabel, optimisationInferenceWorkers)
		print(inferenceWorkersCountLabel, inferenceWorkersCount)
	print("inferenceOnlyRetainPredictedTargetObservedColumn:", inferenceOnlyRetainPredictedTargetObservedColumn)
	print("inferenceOnlyRetainPredictedTargetObservedColumnBeamSearch:", inferenceOnlyRetainPredictedTargetObservedColumnBeamSearch)
	print("trainStoreFeatureMapsGlobally:", trainStoreFeatureMapsGlobally)
	if(optimiseInferenceCPUthreads):
		print("optimiseInferenceCPUthreads:", optimiseInferenceCPUthreads)
		print("inferenceCPUthreads:", inferenceCPUthreads)
	if(optimiseInferenceSparseSomaDecay):
		print("optimiseInferenceSparseSomaDecay:", optimiseInferenceSparseSomaDecay)
	if(optimiseInferenceCandidateLookup):
		print("optimiseInferenceCandidateLookup:", optimiseInferenceCandidateLookup)
	if(optimiseInferenceSparsePropagation):
		print("optimiseInferenceSparsePropagation:", optimiseInferenceSparsePropagation)
	if(optimiseInferenceSparseColumnAdvance):
		print(inferenceSparseColumnAdvanceOptionName, optimiseInferenceSparseColumnAdvance)
	if(optimiseInferenceSparseBurst):
		print("optimiseInferenceSparseBurst:", optimiseInferenceSparseBurst)
	print("")
	print("#Segment activation time;")
	print("inferenceUseNeuronFeaturePropertiesTime:", inferenceUseNeuronFeaturePropertiesTime)
	print("inferenceUseNeuronFeaturePropertiesTimeExact:", inferenceUseNeuronFeaturePropertiesTimeExact)
	print("")
	print("#Array properties;")
	print("arrayIndexPropertiesEfficient:", arrayIndexPropertiesEfficient)
	print("trainConnectionStrengthNormaliseWrtContextLength:", trainConnectionStrengthNormaliseWrtContextLength)
	if(trainConnectionStrengthNormaliseWrtContextLength):
		print("trainConnectionStrengthProximityScale:", trainConnectionStrengthProximityScale)
		print("trainConnectionStrengthProximityExponent:", trainConnectionStrengthProximityExponent)
		print("trainConnectionStrengthProximityDistanceOffset:", trainConnectionStrengthProximityDistanceOffset)
	print("")
	print("#SANI;")
	print("useSANI:", useSANI)
	print("")
	print("#Immediate (direct) connections;")
	print("enforceDirectConnections:", enforceDirectConnections)
	print("enforceDirectConnectionsSANI:", enforceDirectConnectionsSANI)
	print("predictionEnsureConnectedToPreviousPrediction:", predictionEnsureConnectedToPreviousPrediction)
	print("")
	print("#Concept column delimiters:")
	print("pretrainConceptColumnsDelimitByPOSenforce:", pretrainConceptColumnsDelimitByPOSenforce)
	print("")
	print("#Beam search;")
	if(useInference):
		print("inferenceBeamSearch:", inferenceBeamSearch)
		print("inferenceBeamWidth:", inferenceBeamWidth)
		print("inferenceBeamDepth:", inferenceBeamDepth)
	print("")
	print("#Inference activations;")
	if(useInference):
		print("inferenceConnectionsStrengthBoolean:", inferenceConnectionsStrengthBoolean)
		print("inferenceSegmentActivationsBoolean:", inferenceSegmentActivationsBoolean)
		if(inferenceSegmentActivationsBoolean):
			print("inferenceSegmentActivationsBooleanFeatureSegmentsOnly:", inferenceSegmentActivationsBooleanFeatureSegmentsOnly)
		print("inferenceSourceActivationsBoolean:", inferenceSourceActivationsBoolean)
	print("")
	print("#Train optimisations;")
	#print("optimiseTrainParallelisation1:", optimiseTrainParallelisation1)
	#print("optimiseTrainParallelisation2a:", optimiseTrainParallelisation2a)
	#print("optimiseTrainParallelisation2b:", optimiseTrainParallelisation2b)
	#print("optimiseTrainParallelisation2c:", optimiseTrainParallelisation2c)
	#print("optimiseTrainParallelisation2d:", optimiseTrainParallelisation2d)
	#print("optimiseTrainParallelisation2e:", optimiseTrainParallelisation2e)
	#print("optimiseTrainParallelisation2f:", optimiseTrainParallelisation2f)
	#print("optimiseTrainParallelisation3a:", optimiseTrainParallelisation3a)
	#print("optimiseTrainParallelisation3b:", optimiseTrainParallelisation3b)
	#print("optimiseTrainParallelisation3c:", optimiseTrainParallelisation3c)
	#print("optimiseTrainParallelisation3d:", optimiseTrainParallelisation3d)
	print("trainSequenceObservedColumnsUseSequenceFeaturesOnly:", trainSequenceObservedColumnsUseSequenceFeaturesOnly)
	print("trainSequenceObservedColumnsMatchSequenceWords:", trainSequenceObservedColumnsMatchSequenceWords)
	if(patchTrainColumnStepsRepeatedColumns):
		print(patchTrainColumnStepsConfigurationLabel, patchTrainColumnStepsRepeatedColumns)
	print("optimisationCombineSparseUpdatesPerSequence:", optimisationCombineSparseUpdatesPerSequence)
	print("optimisationUseCUDAObservedColumnUpdateKernel:", optimisationUseCUDAObservedColumnUpdateKernel)
	print("optimisationGetTrainRequiredSourceFeatureIndicesByObservedColumnVectorize:", optimisationGetTrainRequiredSourceFeatureIndicesByObservedColumnVectorize)
	print("optimisationGetFeatureConnectionsForSourceFeatureCache:", optimisationGetFeatureConnectionsForSourceFeatureCache)
	if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
		print("optimisationStoreDatabaseResidentCoordinatesAsInt32:", optimisationStoreDatabaseResidentCoordinatesAsInt32)
	print("optimisationNormaliseSourceFeatureIndicesDisabled:", optimisationNormaliseSourceFeatureIndicesDisabled)
	print("optimisationObservedColumnsWriteMetadataCheck:", optimisationObservedColumnsWriteMetadataCheck)
	print("")
	print("#Draw;")
	print("drawSegments:", drawSegments)
	print("drawBranches:", drawBranches)
	print("drawRelationTypes:", drawRelationTypes)
	print("drawDelimiters:", drawDelimiters)
	print("drawDefault:", drawDefault)
	print("drawNetworkDuringTrainSave:", drawNetworkDuringTrainSave)
	if(useInference):
		print("drawNetworkDuringInferenceSave:", drawNetworkDuringInferenceSave)
	print("drawNetworkSaveFormatVector:", drawNetworkSaveFormatVector)
	print("")
	print("#Database save paths;")
	if(executionMode=="inference" or executionMode=="trainAndInference"):
		print("inferencePromptFileName:", inferencePromptFileName)
	print("")
	print("#SANI settings;")
	if(useSANI):
		print("useSANIcolumns:", useSANIcolumns)
		print("useSANIfeatures:", useSANIfeatures)
		print("useSANIfeaturesAndColumns:", useSANIfeaturesAndColumns)
		print("SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens:", SANIfeaturesLinkFirstSegmentToAllPriorTrainSeqTokens)
		print("SANIcolumnsLinkFirstSegmentToAllPriorTrainSeqTokens:", SANIcolumnsLinkFirstSegmentToAllPriorTrainSeqTokens)
		if(useSANIfeaturesAndColumns):
			print("arrayNumberOfSegmentsColumnType: ", arrayNumberOfSegmentsColumnType)
			print("arrayNumberOfSegmentsFeatureType: ", arrayNumberOfSegmentsFeatureType)
			print("arrayNumberOfColumnsPerColumnTypeSegment: ", arrayNumberOfColumnsPerColumnTypeSegment)
			print("arrayNumberOfFeaturesPerFeatureTypeSegment: ", arrayNumberOfFeaturesPerFeatureTypeSegment)
			if(debugInferenceMaxSegmentsPropagation):
				print(f"{inferenceMaxSegmentsPropagationTypeF=}, {inferenceMaxSegmentsPropagationTypeC=}")
				print(f"{inferenceFirstEnabledFeatureSegment=}, {inferenceFirstEnabledColumnSegment=}")
		print("arrayNumberOfSegments: ", arrayNumberOfSegments)
		print("algorithmMatrixSANImethod: ", algorithmMatrixSANImethod)
		if(inferenceLeakyIntegrateAndFire or algorithmMatrixSANImethod=="enforceActivationAcrossSegments"):
			print("algorithmMatrixSANIenforceRequirement: ", algorithmMatrixSANIenforceRequirement)
		print("enforceSequentialActivation: ", enforceSequentialActivation)
	print("")
	print("#Auxiliary neurons;")
	print("inferenceInferMissingFeatures:", inferenceInferMissingFeatures)
	print("auxiliaryNeurons:", auxiliaryNeurons)
	if(auxiliaryNeurons):
		print("auxiliaryNeuronsPOS:", auxiliaryNeuronsPOS)
		print("auxiliaryNeuronsAuto:", auxiliaryNeuronsAuto)
		if(auxiliaryNeuronsPOS):
			print("auxiliaryNeuronsPOSlemma:", auxiliaryNeuronsPOSlemma)
			print("auxiliaryNeuronsPOSpartOfSpeech:", auxiliaryNeuronsPOSpartOfSpeech)
			print("auxiliaryNeuronsPOSsubwordRole:", auxiliaryNeuronsPOSsubwordRole)
			print("auxiliaryNeuronsPOSLemmaActivationWeight:", auxiliaryNeuronsPOSLemmaActivationWeight)
			print("auxiliaryNeuronsPOSPartOfSpeechActivationWeight:", auxiliaryNeuronsPOSPartOfSpeechActivationWeight)
			print("auxiliaryNeuronsPOSSubwordRoleActivationWeight:", auxiliaryNeuronsPOSSubwordRoleActivationWeight)
			print("auxiliaryNeuronsPOSRegistrationThreshold:", auxiliaryNeuronsPOSRegistrationThreshold)
	print("")
	print("#Tokeniser settings;")
	print("tokeniserSubword:", tokeniserSubword)
	if(tokeniserSubword):
		print("tokeniserSubwordPOS:", tokeniserSubwordPOS)
		print("tokeniserSubwordColumnIdentificationByFirstNounToken:", tokeniserSubwordColumnIdentificationByFirstNounToken)
		print("tokeniserSubwordColumnIdentificationByConsecutiveNounTokens:", tokeniserSubwordColumnIdentificationByConsecutiveNounTokens)
		print("tokeniserSubwordColumnIdentificationByLemma:", tokeniserSubwordColumnIdentificationByLemma)
		print("maxSequenceLengthTokens:", maxSequenceLengthTokens)
		print("tokenisationEnforcePrecharacterByteLimit:", tokenisationEnforcePrecharacterByteLimit)
		if(tokenisationEnforcePrecharacterByteLimit):
			print("tokenisationPrecharacterByteLimit:", tokenisationPrecharacterByteLimit)
		print("useDedicatedFeatureListsSubword:", useDedicatedFeatureListsSubword)
		print("useDedicatedConceptListsSubword:", useDedicatedConceptListsSubword)
	print("")
	print("************************************ ")
	
