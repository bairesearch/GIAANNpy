"""GIAANNcmn_databaseNetworkFiles.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common database Network Files

"""

import torch as pt
import pickle
import os
import time
import subprocess

from GIAANNcmn_globalDefs import *
if(optimiseTrainSequenceBatch):
	import GIAANNcmn_trainSequenceBatch
import GIAANNcmn_debug
import GIAANNcmn_count


def prepareDatabaseFilesStartup():
	if(inferenceRequireExistingDatabase):
		if(not os.path.isdir(databaseFolder)):
			raise RuntimeError(inferenceRequireExistingDatabaseError + databaseFolder)
	if(useDrawNetworkIndependently):
		if(not os.path.isdir(databaseFolder)):
			raise RuntimeError("prepareDatabaseFilesStartup error: useDrawNetworkIndependently requires existing databaseFolder = " + databaseFolder)
		return
	if(os.path.isdir(observedColumnsDir)):
		if(not trainLoadExistingDatabase):
			clearDatabaseFiles()
	else:
		os.makedirs(observedColumnsDir, exist_ok=True)
	return

def copyTemplateDatasetFilesToDatabaseFolder():
	if(inferenceCopyTemplateDatasets):
		import glob
		import shutil
		if(not os.path.isdir(databaseFolderTemplate)):
			raise RuntimeError("copyTemplateDatasetFilesToDatabaseFolder error: missing databaseFolderTemplate = " + databaseFolderTemplate)
		templateDatasetFilePaths = sorted(glob.glob(os.path.join(databaseFolderTemplate, databaseFolderTemplateDatasetFileNamePattern)))
		if(len(templateDatasetFilePaths) == 0):
			raise RuntimeError("copyTemplateDatasetFilesToDatabaseFolder error: no template dataset files found in databaseFolderTemplate = " + databaseFolderTemplate)
		os.makedirs(databaseFolder, exist_ok=True)
		for templateDatasetFilePath in templateDatasetFilePaths:
			if(not os.path.isfile(templateDatasetFilePath)):
				raise RuntimeError("copyTemplateDatasetFilesToDatabaseFolder error: template dataset path is not a file = " + templateDatasetFilePath)
			databaseDatasetFilePath = os.path.join(databaseFolder, os.path.basename(templateDatasetFilePath))
			shutil.copy2(templateDatasetFilePath, databaseDatasetFilePath)
	return

def clearDatabaseFiles():
	databaseFolderPath = os.path.abspath(os.path.join(os.path.dirname(__file__), databaseFolder))
	clearScriptPath = os.path.join(databaseFolderPath, databaseClearScriptName)
	clearScriptExecutionPath = "./" + databaseClearScriptName
	if(not os.path.isdir(databaseFolderPath)):
		raise RuntimeError("clearDatabaseFiles error: missing databaseFolder = " + databaseFolderPath)
	if(not os.path.isfile(clearScriptPath)):
		raise RuntimeError("clearDatabaseFiles error: missing clear.sh = " + clearScriptPath)
	clearResult = subprocess.run(["bash", clearScriptExecutionPath], cwd=databaseFolderPath, check=False)
	if(clearResult.returncode != 0):
		raise RuntimeError("clearDatabaseFiles error: clear.sh failed with return code " + str(clearResult.returncode))
	if(trainUpgradeLearnEightLagInputs):
		inputFile = os.path.join(databaseFolderPath, upgradeInputStorageName)
		if(os.path.isfile(inputFile)):
			os.remove(inputFile)
	if(inferenceUpgradeLearnSharedInputDendriticBranches):
		branchFile = os.path.join(databaseFolderPath, upgradeBranchStorageName)
		if(os.path.isfile(branchFile)):
			os.remove(branchFile)
	return

def pathExists(pathName):
	if(os.path.exists(pathName)):
		return True
	else:
		return False
	
def loadDictFile(dictFileName):
	with open(dictFileName, 'rb') as fIn:
		dictionary = pickle.load(fIn)
	return dictionary

def saveDictFile(dictFileName, dictObject):
	# Save dictionary to disk
	with open(dictFileName, 'wb') as fOut:
		pickle.dump(dictObject, fOut)

def loadListFile(listFileName):
	with open(listFileName, 'rb') as fIn:
		listObject = pickle.load(fIn)
	return listObject

def saveListFile(listFileName, listObject):
	# Save list to disk
	with open(listFileName, 'wb') as fOut:
		pickle.dump(listObject, fOut)

def getObservedColumnFolder(conceptIndex):
	result = os.path.join(observedColumnsDir, observedColumnFolderNamePrefix + str(int(conceptIndex)))
	return result

def getObservedColumnMetadataFile(conceptIndex):
	result = os.path.join(getObservedColumnFolder(conceptIndex), observedColumnMetadataFileName)
	return result

def getObservedColumnFeatureConnectionsFolder(conceptIndex):
	result = os.path.join(getObservedColumnFolder(conceptIndex), observedColumnFeatureConnectionsFolderName)
	return result

def getObservedColumnFeatureNeuronsFileBaseName():
	result = observedColumnFeatureNeuronsTensorName
	return result

def getObservedColumnSourceFeatureConnectionsFileBaseName(sourceFeatureIndex):
	result = observedColumnSourceFeatureConnectionsFileNamePrefix + str(int(sourceFeatureIndex))
	return result

def parseObservedColumnSourceFeatureConnectionsFileBaseName(fileBaseName):
	if(not fileBaseName.startswith(observedColumnSourceFeatureConnectionsFileNamePrefix)):
		raise RuntimeError(f"Invalid observed column source feature file name: {fileBaseName}")
	fileIndexText = fileBaseName[len(observedColumnSourceFeatureConnectionsFileNamePrefix):]
	if(fileIndexText == "" or not fileIndexText.isdigit()):
		raise RuntimeError(f"Invalid observed column source feature file name: {fileBaseName}")
	result = int(fileIndexText)
	return result

def getObservedColumnLegacyMetadataFile(conceptIndex):
	result = os.path.join(observedColumnsDir, str(conceptIndex) + observedColumnLegacyMetadataFileSuffix)
	return result

def getObservedColumnLegacyConnectionsFile(conceptIndex):
	result = os.path.join(observedColumnsDir, str(conceptIndex) + observedColumnLegacyFeatureConnectionsTensorNameSuffix + pytorchTensorFileExtension)
	return result

def getObservedColumnLegacyFeatureNeuronsFile(conceptIndex):
	result = os.path.join(observedColumnsDir, str(conceptIndex) + observedColumnLegacyFeatureNeuronsTensorNameSuffix + pytorchTensorFileExtension)
	return result

def ensureObservedColumnFolderExists(conceptIndex):
	columnFolder = getObservedColumnFolder(conceptIndex)
	connectionsFolder = getObservedColumnFeatureConnectionsFolder(conceptIndex)
	os.makedirs(columnFolder, exist_ok=True)
	os.makedirs(connectionsFolder, exist_ok=True)
	return

def validateObservedColumnStorageFormat(conceptIndex):
	legacyMetadataFile = getObservedColumnLegacyMetadataFile(conceptIndex)
	legacyConnectionsFile = getObservedColumnLegacyConnectionsFile(conceptIndex)
	legacyFeatureNeuronsFile = getObservedColumnLegacyFeatureNeuronsFile(conceptIndex)
	if(pathExists(legacyMetadataFile) or pathExists(legacyConnectionsFile) or pathExists(legacyFeatureNeuronsFile)):
		raise RuntimeError(f"Observed column storage format has changed for conceptIndex={conceptIndex}. Clear and rebuild the database.")
	return

def observedColumnMetadataExists(conceptIndex):
	validateObservedColumnStorageFormat(conceptIndex)
	result = pathExists(getObservedColumnMetadataFile(conceptIndex))
	return result

def observedColumnHasPersistedData(conceptIndex):
	validateObservedColumnStorageFormat(conceptIndex)
	result = False
	columnFolder = getObservedColumnFolder(conceptIndex)
	connectionsFolder = getObservedColumnFeatureConnectionsFolder(conceptIndex)
	featureNeuronsFile = os.path.join(columnFolder, getObservedColumnFeatureNeuronsFileBaseName() + pytorchTensorFileExtension)
	if(pathExists(getObservedColumnMetadataFile(conceptIndex))):
		result = True
	elif(pathExists(featureNeuronsFile)):
		result = True
	elif(pathExists(connectionsFolder)):
		for fileName in os.listdir(connectionsFolder):
			if(fileName.endswith(pytorchTensorFileExtension)):
				result = True
				break
	if(trainVerifyConnectionNonexistentAcrossBranchesOptimisation2):
		if(pathExists(os.path.join(connectionsFolder, branchVerifyPackedFileName))):
			result = True
	return result

def observedColumnHasConsistentPersistedMetadata(conceptIndex):
	validateObservedColumnStorageFormat(conceptIndex)
	result = True
	if(observedColumnHasPersistedData(conceptIndex)):
		if(not observedColumnMetadataExists(conceptIndex)):
			result = False
	return result

def listPersistedObservedColumnConceptIndices():
	result = []
	if(pathExists(observedColumnsDir)):
		for folderName in os.listdir(observedColumnsDir):
			if(folderName.startswith(observedColumnFolderNamePrefix)):
				conceptIndexText = folderName[len(observedColumnFolderNamePrefix):]
				if(conceptIndexText == "" or not conceptIndexText.isdigit()):
					raise RuntimeError("listPersistedObservedColumnConceptIndices error: invalid observed column folder name = " + folderName)
				conceptIndex = int(conceptIndexText)
				if(observedColumnHasPersistedData(conceptIndex)):
					result.append(conceptIndex)
	result.sort()
	return result

def listObservedColumnSourceFeatureIndices(conceptIndex):
	validateObservedColumnStorageFormat(conceptIndex)
	connectionsFolder = getObservedColumnFeatureConnectionsFolder(conceptIndex)
	indices = []
	if(trainVerifyConnectionNonexistentAcrossBranchesOptimisation2):
		import GIAANNcmn_branchVerificationStorage
		indices = GIAANNcmn_branchVerificationStorage.listSources(conceptIndex)
	else:
		if(pathExists(connectionsFolder)):
			for fileName in os.listdir(connectionsFolder):
				if(not fileName.endswith(pytorchTensorFileExtension)):
					continue
				fileStem = fileName[:-len(pytorchTensorFileExtension)]
				indices.append(parseObservedColumnSourceFeatureConnectionsFileBaseName(fileStem))
	indices.sort()
	return indices

def loadFeatureNeuronsGlobalFile(inferenceMode):
	globalFeatureNeurons = loadTensor(databaseFolder, globalFeatureNeuronsFile)
	globalFeatureNeurons = adjustPropertyDimensions(inferenceMode, globalFeatureNeurons, "globalFeatureNeurons")
	globalFeatureNeurons = adjustBranchDimensions(globalFeatureNeurons, "globalFeatureNeurons", expectedRank=5)
	return globalFeatureNeurons

def getTrainToInferencePropertyIndexMap():
	result = {}
	propertyIndexPairs = [
		(arrayIndexPropertiesStrengthIndexTrain, arrayIndexPropertiesStrengthIndexInference),
		(arrayIndexPropertiesPermanenceIndexTrain, arrayIndexPropertiesPermanenceIndexInference),
		(arrayIndexPropertiesActivationIndexTrain, arrayIndexPropertiesActivationIndexInference),
		(arrayIndexPropertiesTimeIndexTrain, arrayIndexPropertiesTimeIndexInference),
		(arrayIndexPropertiesPosIndexTrain, arrayIndexPropertiesPosIndexInference)
	]
	for trainPropertyIndex, inferencePropertyIndex in propertyIndexPairs:
		if(trainPropertyIndex is not None):
			if(inferencePropertyIndex is None):
				raise RuntimeError(f"getTrainToInferencePropertyIndexMap error: missing inference property index for train property index {trainPropertyIndex}")
			result[int(trainPropertyIndex)] = int(inferencePropertyIndex)
	if(len(result) != arrayNumberOfPropertiesTrain):
		raise RuntimeError(f"getTrainToInferencePropertyIndexMap error: expected {arrayNumberOfPropertiesTrain} mapped train properties, got {len(result)}")
	return result

def remapTrainPropertyDimensionsToInference(tensor, tensorName):
	result = tensor
	propertyIndexMap = None
	useIdentityExpansion = False
	if(tensor.shape[0] != arrayNumberOfPropertiesTrain):
		raise RuntimeError(f"{tensorName} train property dimension mismatch: expected {arrayNumberOfPropertiesTrain}, got {tensor.shape[0]}")
	propertyIndexMap = getTrainToInferencePropertyIndexMap()
	if(arrayIndexPropertiesEfficient):
		useIdentityExpansion = True
		for trainPropertyIndex, inferencePropertyIndex in propertyIndexMap.items():
			if(trainPropertyIndex != inferencePropertyIndex):
				useIdentityExpansion = False
	if(useIdentityExpansion):
		if(tensor.is_sparse):
			newSize = list(tensor.size())
			newSize[0] = arrayNumberOfPropertiesInference
			result = expandSparseTensorSize(tensor, newSize, tensorName)
		else:
			newSize = list(tensor.shape)
			newSize[0] = arrayNumberOfPropertiesInference
			result = pt.zeros(newSize, dtype=tensor.dtype, device=tensor.device)
			result[:tensor.shape[0]] = tensor
	else:
		if(tensor.is_sparse):
			tensor = tensor.coalesce()
			indices = tensor.indices().clone()
			values = tensor.values()
			for trainPropertyIndex, inferencePropertyIndex in propertyIndexMap.items():
				propertyMask = indices[0] == trainPropertyIndex
				if(propertyMask.any()):
					indices[0, propertyMask] = inferencePropertyIndex
			newSize = list(tensor.size())
			newSize[0] = arrayNumberOfPropertiesInference
			result = pt.sparse_coo_tensor(indices, values, size=newSize, dtype=tensor.dtype, device=tensor.device).coalesce()
		else:
			newSize = list(tensor.shape)
			newSize[0] = arrayNumberOfPropertiesInference
			result = pt.zeros(newSize, dtype=tensor.dtype, device=tensor.device)
			for trainPropertyIndex, inferencePropertyIndex in propertyIndexMap.items():
				result[inferencePropertyIndex] = tensor[trainPropertyIndex]
	return result
	
def adjustPropertyDimensions(inferenceMode, tensor, tensorName):
	propertyCount = tensor.shape[0]
	result = tensor
	if(inferenceMode):
		if(propertyCount == arrayNumberOfPropertiesInference):
			result = tensor
		elif(propertyCount == arrayNumberOfPropertiesTrain):
			result = remapTrainPropertyDimensionsToInference(tensor, tensorName)
		else:
			raise RuntimeError(f"{tensorName} property dimension mismatch: expected {arrayNumberOfPropertiesInference}, got {propertyCount}")
		'''
		#legacy branches: refactor these if i) the code changes between train and inference, or ii) arrayIndexProperties boolean flags change between train and inference.
		elif(arrayIndexPropertiesActivationCreateInference and arrayIndexPropertiesActivationIndexInference is not None and propertyCount == arrayIndexPropertiesActivationIndexInference and propertyCount < arrayNumberOfPropertiesInference):
			result = insertPropertyDimension(tensor, arrayIndexPropertiesActivationIndexInference, arrayNumberOfPropertiesInference)
		elif(arrayIndexPropertiesTimeCreateInference and arrayIndexPropertiesTimeIndexInference is not None and propertyCount == arrayIndexPropertiesTimeIndexInference and propertyCount < arrayNumberOfPropertiesInference):
			result = insertPropertyDimension(tensor, arrayIndexPropertiesTimeIndexInference, arrayNumberOfPropertiesInference)
		elif(arrayIndexPropertiesActivationCreateInference and not arrayIndexPropertiesActivation and propertyCount == arrayNumberOfPropertiesInference - 1):
			result = insertPropertyDimension(tensor, arrayIndexPropertiesActivationIndexInference, arrayNumberOfPropertiesInference)
		'''	
	else:
		if(propertyCount == arrayNumberOfPropertiesTrain):
			result = tensor
		else:
			raise RuntimeError(f"{tensorName} property dimension mismatch: expected {arrayNumberOfPropertiesTrain}, got {propertyCount}")
	return result

def expandSparseTensorSize(tensor, newSize, tensorName):
	result = tensor
	currentSize = tuple(result.size())
	targetSize = tuple(newSize)
	if(result.layout != pt.sparse_coo):
		raise RuntimeError(f"{tensorName} sparse expansion error: tensor must be sparse COO")
	if(len(currentSize) != len(targetSize)):
		raise RuntimeError(f"{tensorName} sparse expansion error: rank mismatch {len(currentSize)} vs {len(targetSize)}")
	for dimensionIndex in range(len(currentSize)):
		if(targetSize[dimensionIndex] < currentSize[dimensionIndex]):
			raise RuntimeError(f"{tensorName} sparse expansion error: target size {targetSize} shrinks current size {currentSize}")
	result.sparse_resize_(targetSize, result.sparse_dim(), result.dense_dim())
	return result

def insertPropertyDimension(tensor, insertIndex, targetPropertyCount):
	if(tensor.is_sparse):
		tensor = tensor.coalesce()
		indices = tensor.indices()
		values = tensor.values()
		shiftMask = indices[0] >= insertIndex
		if(shiftMask.any()):
			indices = indices.clone()
			indices[0, shiftMask] += 1
		newSize = list(tensor.size())
		newSize[0] = targetPropertyCount
		return pt.sparse_coo_tensor(indices, values, size=newSize, dtype=tensor.dtype, device=tensor.device).coalesce()
	zerosShape = list(tensor.shape)
	zerosShape[0] = 1
	zerosTensor = pt.zeros(zerosShape, dtype=tensor.dtype, device=tensor.device)
	return pt.cat([tensor[:insertIndex], zerosTensor, tensor[insertIndex:]], dim=0)

def adjustBranchDimensions(tensor, tensorName, expectedRank, branchCount=multipleDendriticBranchesNumber):
	if tensor.dim() == expectedRank:
		return expandBranchDimensions(tensor, tensorName, branchCount)
	if tensor.dim() == expectedRank - 1:
		return insertBranchDimension(tensor, tensorName, insertIndex=1, branchCount=branchCount)
	raise RuntimeError(f"{tensorName} branch dimension mismatch: expected rank {expectedRank} or {expectedRank - 1}, got {tensor.dim()}")

def ensureFeatureConnectionsSourceTensorCurrentSize(tensor, targetC, targetF, tensorName):
	result = tensor
	if(result.dim() != 5):
		raise RuntimeError(f"{tensorName} rank mismatch: expected 5, got {result.dim()}")
	currentC = result.size(3)
	currentF = result.size(4)
	if(currentC > targetC or currentF > targetF):
		raise RuntimeError(f"{tensorName} size mismatch: stored size {(currentC, currentF)} exceeds current database size {(targetC, targetF)}")
	if(currentC < targetC or currentF < targetF):
		newSize = list(result.size())
		newSize[3] = targetC
		newSize[4] = targetF
		if(result.is_sparse):
			result = expandSparseTensorSize(result, newSize, tensorName)
		else:
			expandedTensor = pt.zeros(newSize, dtype=result.dtype, device=result.device)
			expandedTensor[:, :, :, :currentC, :currentF] = result
			result = expandedTensor
	return result

def ensureFeatureNeuronsTensorCurrentSize(tensor, targetF, tensorName):
	result = tensor
	if(result.dim() != 4):
		raise RuntimeError(f"{tensorName} rank mismatch: expected 4, got {result.dim()}")
	currentF = result.size(3)
	if(currentF > targetF):
		raise RuntimeError(f"{tensorName} size mismatch: stored feature size {currentF} exceeds current database size {targetF}")
	if(currentF < targetF):
		newSize = list(result.size())
		newSize[3] = targetF
		if(result.is_sparse):
			result = expandSparseTensorSize(result, newSize, tensorName)
		else:
			expandedTensor = pt.zeros(newSize, dtype=result.dtype, device=result.device)
			expandedTensor[:, :, :, :currentF] = result
			result = expandedTensor
	return result

def insertBranchDimension(tensor, tensorName, insertIndex, branchCount):
	if tensor.is_sparse:
		tensor = tensor.coalesce()
		indices = tensor.indices()
		values = tensor.values()
		branchRow = pt.zeros((1, indices.shape[1]), dtype=indices.dtype, device=indices.device)
		newIndices = pt.cat([indices[:insertIndex], branchRow, indices[insertIndex:]], dim=0)
		newSize = list(tensor.size())
		newSize.insert(insertIndex, branchCount)
		return pt.sparse_coo_tensor(newIndices, values, size=newSize, dtype=tensor.dtype, device=tensor.device).coalesce()
	tensor = tensor.unsqueeze(insertIndex)
	return expandBranchDimensions(tensor, tensorName, branchCount)

def expandBranchDimensions(tensor, tensorName, branchCount):
	currentBranches = tensor.size(1)
	if currentBranches == branchCount:
		return tensor
	if branchCount == 1 and currentBranches > 1:
		if tensor.is_sparse:
			tensor = tensor.coalesce()
			indices = tensor.indices()
			values = tensor.values()
			if indices.shape[1] == 0:
				newSize = list(tensor.size())
				newSize[1] = 1
				return pt.sparse_coo_tensor(indices, values, size=newSize, dtype=tensor.dtype, device=tensor.device).coalesce()
			indices = indices.clone()
			indices[1] = 0
			newSize = list(tensor.size())
			newSize[1] = 1
			return pt.sparse_coo_tensor(indices, values, size=newSize, dtype=tensor.dtype, device=tensor.device).coalesce()
		return tensor.sum(dim=1, keepdim=True)
	if currentBranches < branchCount:
		if tensor.is_sparse:
			newSize = list(tensor.size())
			newSize[1] = branchCount
			return expandSparseTensorSize(tensor, newSize, tensorName)
		padShape = list(tensor.shape)
		padShape[1] = branchCount - currentBranches
		padTensor = pt.zeros(padShape, dtype=tensor.dtype, device=tensor.device)
		return pt.cat([tensor, padTensor], dim=1)
	raise RuntimeError(f"{tensorName} branch dimension mismatch: expected {branchCount}, got {currentBranches}")


def saveData(databaseNetworkObject, observedColumnsDict, sequenceCount, forceSaveGlobalState=False):
	if(optimiseTrainSequenceBatch):
		GIAANNcmn_trainSequenceBatch.flushDatabase(databaseNetworkObject)
	saveDataStartTime = None
	saveObservedColumnsStartTime = None
	if(debugPrintTrainSectionTimes):
		saveDataStartTime = time.perf_counter()

	if not forceSaveGlobalState:
		if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
			# Save observed columns to disk
			if(debugPrintTrainSectionTimes):
				saveObservedColumnsStartTime = time.perf_counter()
			for observedColumn in observedColumnsDict.values():
				saveAllSourceFeatures = False
				observedColumn.saveToDisk(saveAllSourceFeatures)
			if(debugPrintTrainSectionTimes):
				GIAANNcmn_debug.debugTrainSectionTimesAdd(databaseNetworkObject, "saveData.observedColumn.saveToDisk", time.perf_counter() - saveObservedColumnsStartTime)
		else:
			printe("GIAANNcmn_databaseNetworkFiles:saveData():!forceSaveGlobalState requires !storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam")
			
	saveGlobalState = ((sequenceCount + 1) % saveGlobalFeatureNeuronsRate == 0) or forceSaveGlobalState
	if(saveGlobalState):
		# Save global feature neuron arrays if configured globally, required by inference, or generated at train end.
		if(storeDatabaseGlobalFeatureNeuronsInRam or databaseNetworkObject.inferenceMode):
			saveTensor(databaseNetworkObject.globalFeatureNeurons, databaseFolder, globalFeatureNeuronsFile)
		else:
			if(trainEndGenerateGlobalFeatureNeuronsTensor):
				if(forceSaveGlobalState):
					globalFeatureNeurons = generateGlobalFeatureNeuronsTensor(databaseNetworkObject, useRAMcolumnFeatureNeurons=storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam)
					saveTensor(globalFeatureNeurons, databaseFolder, globalFeatureNeuronsFile)

		saveDictFile(conceptColumnsDictFile, databaseNetworkObject.conceptColumnsDict)
		saveDictFile(conceptFeaturesDictFile, databaseNetworkObject.conceptFeaturesDict)
		if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
			import GIAANNnlp_auxiliaryNeuronsSimilarWords
			GIAANNnlp_auxiliaryNeuronsSimilarWords.saveDatabaseAuxiliaryFeatureMaps(databaseNetworkObject)

		if(conceptColumnsDelimitByPOS):
			if(detectReferenceSetDelimitersBetweenNouns):
				conceptFeaturesReferenceSetDelimiterProbabilisticDict = dict(enumerate(databaseNetworkObject.conceptFeaturesReferenceSetDelimiterProbabilisticList))
				saveDictFile(conceptFeaturesReferenceSetDelimiterProbabilisticListFile, conceptFeaturesReferenceSetDelimiterProbabilisticDict)
				conceptFeaturesReferenceSetDelimiterDeterministicDict = dict(enumerate(databaseNetworkObject.conceptFeaturesReferenceSetDelimiterDeterministicList))
				saveDictFile(conceptFeaturesReferenceSetDelimiterDeterministicListFile, conceptFeaturesReferenceSetDelimiterDeterministicDict)
			else:
				conceptFeaturesReferenceSetDelimiterDict = dict(enumerate(databaseNetworkObject.conceptFeaturesReferenceSetDelimiterList))
				saveDictFile(conceptFeaturesReferenceSetDelimiterListFile, conceptFeaturesReferenceSetDelimiterDict)
	
	if(trainUpgradeLearnEightLagInputs and not databaseNetworkObject.inferenceMode):
		databaseNetworkObject.eightLagInputs.connection.commit()
	if(inferenceUpgradeLearnSharedInputDendriticBranches and not databaseNetworkObject.inferenceMode):
		databaseNetworkObject.sharedInputBranches.commit()
	if(debugPrintTrainSectionTimes):
		GIAANNcmn_debug.debugTrainSectionTimesAdd(databaseNetworkObject, "saveData.total", time.perf_counter() - saveDataStartTime)

def generateGlobalFeatureNeuronsTensor(databaseNetworkObject, useRAMcolumnFeatureNeurons):
	if(optimiseTrainSequenceBatch):
		GIAANNcmn_trainSequenceBatch.flushDatabase(databaseNetworkObject)
	if(databaseNetworkObject is None):
		raise RuntimeError("generateGlobalFeatureNeuronsTensor error: databaseNetworkObject is None")
	if(storeDatabaseGlobalFeatureNeuronsInRam or databaseNetworkObject.inferenceMode):
		if(not inferenceStartGenerateGlobalFeatureNeuronsTensor):
			raise RuntimeError("generateGlobalFeatureNeuronsTensor error: global feature neuron storage must be disabled unless inferenceStartGenerateGlobalFeatureNeuronsTensor is enabled")
	if(not trainEndGenerateGlobalFeatureNeuronsTensor and not inferenceStartGenerateGlobalFeatureNeuronsTensor):
		raise RuntimeError("generateGlobalFeatureNeuronsTensor error: trainEndGenerateGlobalFeatureNeuronsTensor or inferenceStartGenerateGlobalFeatureNeuronsTensor must be True")
	conceptIndicesAll = sorted(int(conceptIndex) for conceptIndex in databaseNetworkObject.conceptColumnsDict.values())
	if(len(conceptIndicesAll) != databaseNetworkObject.c):
		raise RuntimeError("generateGlobalFeatureNeuronsTensor error: concept index count mismatch")
	for expectedConceptIndex, conceptIndex in enumerate(conceptIndicesAll):
		if(conceptIndex != expectedConceptIndex):
			raise RuntimeError(f"generateGlobalFeatureNeuronsTensor error: concept indices must be contiguous from 0; found {conceptIndex} at position {expectedConceptIndex}")
	targetSize = (databaseNetworkObject.arrayNumberOfProperties, multipleDendriticBranchesNumber, arrayNumberOfSegments, databaseNetworkObject.c, databaseNetworkObject.f)
	combinedIndicesList = []
	combinedValuesList = []
	observedColumnsByConceptIndex = None
	conceptIndicesToMaterialise = conceptIndicesAll
	if(useRAMcolumnFeatureNeurons):
		if(databaseNetworkObject.observedColumnsDictRAM is None):
			raise RuntimeError("generateGlobalFeatureNeuronsTensor error: observedColumnsDictRAM is None")
		if(not databaseNetworkObject.observedColumnsRAMLoaded):
			raise RuntimeError("generateGlobalFeatureNeuronsTensor error: observedColumnsRAMLoaded is False")
		observedColumnsByConceptIndex = {}
		for observedColumn in databaseNetworkObject.observedColumnsDictRAM.values():
			if(observedColumn is None):
				raise RuntimeError("generateGlobalFeatureNeuronsTensor error: observedColumn is None in observedColumnsDictRAM")
			conceptIndex = int(observedColumn.conceptIndex)
			if(conceptIndex in observedColumnsByConceptIndex):
				raise RuntimeError(f"generateGlobalFeatureNeuronsTensor error: duplicate observed column for conceptIndex {conceptIndex}")
			observedColumnsByConceptIndex[conceptIndex] = observedColumn
		if(useDedicatedConceptsLists):
			conceptIndicesToMaterialise = sorted(observedColumnsByConceptIndex.keys())
	elif(useDedicatedConceptsLists):
		conceptIndicesToMaterialise = listPersistedObservedColumnConceptIndices()
	for conceptIndex in conceptIndicesToMaterialise:
		if(conceptIndex < 0 or conceptIndex >= databaseNetworkObject.c):
			raise RuntimeError("generateGlobalFeatureNeuronsTensor error: concept index to materialise out of range")
		featureNeurons = None
		featureNeuronsTensorName = f"lowMemGlobalFeatureNeurons[{conceptIndex}]"
		if(useRAMcolumnFeatureNeurons):
			if(conceptIndex not in observedColumnsByConceptIndex):
				raise RuntimeError(f"generateGlobalFeatureNeuronsTensor error: missing RAM observed column for conceptIndex {conceptIndex}")
			featureNeurons = observedColumnsByConceptIndex[conceptIndex].featureNeurons
			if(featureNeurons is None):
				raise RuntimeError(f"generateGlobalFeatureNeuronsTensor error: featureNeurons is None for conceptIndex {conceptIndex}")
			featureNeurons = adjustPropertyDimensions(databaseNetworkObject.inferenceMode, featureNeurons, featureNeuronsTensorName)
			featureNeurons = adjustBranchDimensions(featureNeurons, featureNeuronsTensorName, expectedRank=4)
		else:
			featureNeuronsFilePath = os.path.join(getObservedColumnFolder(conceptIndex), getObservedColumnFeatureNeuronsFileBaseName() + pytorchTensorFileExtension)
			if(pathExists(featureNeuronsFilePath)):
				featureNeurons = loadObservedColumnFeatureNeuronsTensor(databaseNetworkObject, conceptIndex, targetDevice=deviceFileIO, ensureCurrentSizeOnLoad=False)
			else:
				emptyIndices = pt.empty((4, 0), dtype=pt.long, device=deviceFileIO)
				emptyValues = pt.empty((0,), dtype=arrayType, device=deviceFileIO)
				featureNeurons = pt.sparse_coo_tensor(emptyIndices, emptyValues, size=(databaseNetworkObject.arrayNumberOfProperties, multipleDendriticBranchesNumber, arrayNumberOfSegments, databaseNetworkObject.f), dtype=arrayType, device=deviceFileIO)
		featureNeurons = ensureFeatureNeuronsTensorCurrentSize(featureNeurons, databaseNetworkObject.f, featureNeuronsTensorName)
		if(featureNeurons.device != deviceFileIO):
			featureNeurons = featureNeurons.to(deviceFileIO)
		if(featureNeurons.layout != pt.sparse_coo):
			featureNeurons = featureNeurons.to_sparse()
		featureNeurons = featureNeurons.coalesce()
		if(featureNeurons._nnz() > 0):
			featureIndices = featureNeurons.indices()
			featureValues = featureNeurons.values()
			conceptIndexRow = pt.full((1, featureIndices.shape[1]), conceptIndex, dtype=pt.long, device=featureIndices.device)
			globalIndices = pt.cat([featureIndices[0:3], conceptIndexRow, featureIndices[3:4]], dim=0)
			combinedIndicesList.append(globalIndices)
			combinedValuesList.append(featureValues)
	if(len(combinedIndicesList) > 0):
		combinedIndices = pt.cat(combinedIndicesList, dim=1)
		combinedValues = pt.cat(combinedValuesList, dim=0)
		result = pt.sparse_coo_tensor(combinedIndices, combinedValues, size=targetSize, dtype=arrayType, device=deviceFileIO).coalesce()
	else:
		emptyIndices = pt.empty((len(targetSize), 0), dtype=pt.long, device=deviceFileIO)
		emptyValues = pt.empty((0,), dtype=arrayType, device=deviceFileIO)
		result = pt.sparse_coo_tensor(emptyIndices, emptyValues, size=targetSize, dtype=arrayType, device=deviceFileIO)
	return result

def generateObservedColumnMetadataData(observedColumn):
	if(trainStoreFeatureMapsGlobally):
		result = {
			'conceptIndex': observedColumn.conceptIndex,
			'nextFeatureIndex': observedColumn.nextFeatureIndex,
			'featureConnectionsFormat': observedColumnFeatureConnectionsFormat
		}
	else:
		result = {
			'conceptIndex': observedColumn.conceptIndex,
			'featureWordToIndex': observedColumn.featureWordToIndex,
			'featureIndexToWord': observedColumn.featureIndexToWord,
			'nextFeatureIndex': observedColumn.nextFeatureIndex,
			'featureConnectionsFormat': observedColumnFeatureConnectionsFormat
		}
	return result

def generateObservedColumnMetadataSignature(metadataData):
	if('featureConnectionsFormat' not in metadataData):
		raise RuntimeError("generateObservedColumnMetadataSignature error: missing featureConnectionsFormat")
	if(trainStoreFeatureMapsGlobally):
		result = (int(metadataData['conceptIndex']), int(metadataData['nextFeatureIndex']), metadataData['featureConnectionsFormat'])
	else:
		result = (int(metadataData['conceptIndex']), tuple(sorted(metadataData['featureWordToIndex'].items())), tuple(sorted(metadataData['featureIndexToWord'].items())), int(metadataData['nextFeatureIndex']), metadataData['featureConnectionsFormat'])
	return result
		
def observedColumnSaveToDisk(self, saveAllSourceFeatures, resizeFeatureTensorsToCurrentSize=False):
	"""
	Save the observed column data to disk.
	"""
	if(optimiseTrainSequenceBatch):
		GIAANNcmn_trainSequenceBatch.flushDatabase(self.databaseNetworkObject)
	validateObservedColumnStorageFormat(self.conceptIndex)
	ensureObservedColumnFolderExists(self.conceptIndex)
	if(resizeFeatureTensorsToCurrentSize):
		self.ensureRAMdatabaseFeatureTensorSizes()
	
	data = generateObservedColumnMetadataData(self)
	if(optimisationObservedColumnsWriteMetadataCheck):
		metadataSignature = generateObservedColumnMetadataSignature(data)
		metadataNeedsWrite = getattr(self, "savedMetadataSignature", None) != metadataSignature
		if(metadataNeedsWrite):
			with open(getObservedColumnMetadataFile(self.conceptIndex), 'wb') as f:
				pickle.dump(data, f)
			self.savedMetadataSignature = metadataSignature
	else:
		with open(getObservedColumnMetadataFile(self.conceptIndex), 'wb') as f:
			pickle.dump(data, f)
	
	if(saveAllSourceFeatures):
		sourceFeatureIndicesToSave = None
	else:
		if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
			if(self.hasTrainPreparedSourceFeatureIndices()):
				sourceFeatureIndicesToSave = self.getTrainPreparedSourceFeatureIndices()
			elif(optimisationArrayIndexPropertiesEfficientSerialConnections):
				if(len(self.loadedSourceFeatureIndices) == 0):
					sourceFeatureIndicesToSave = []
				else:
					raise RuntimeError("observedColumnSaveToDisk error: optimisationArrayIndexPropertiesEfficientSerialConnections requires trainPreparedSourceFeatureIndices for loaded source feature tensors")
			else:
				raise RuntimeError("observedColumnSaveToDisk(saveAllSourceFeatures) requires self.hasTrainPreparedSourceFeatureIndices() or optimisationArrayIndexPropertiesEfficientSerialConnections")
		else:
			raise RuntimeError("observedColumnSaveToDisk(saveAllSourceFeatures) requires !storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam")
	self.saveLoadedSourceFeatureConnectionsToDisk(sourceFeatureIndicesToSave)
	if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
		import GIAANNnlp_auxiliaryNeuronsSimilarWords
		GIAANNnlp_auxiliaryNeuronsSimilarWords.saveObservedColumnAuxiliaryFeatureConnectionsToDisk(self, saveAllSourceFeatures)
	if(auxiliaryNeurons and auxiliaryNeuronsAuto and trainReverseConnections):
		import GIAANNnlp_auxiliaryNeuronsAuto
		GIAANNnlp_auxiliaryNeuronsAuto.saveObservedColumnReverseFeatureConnectionsToDisk(self, saveAllSourceFeatures)
	
	if(not (storeDatabaseGlobalFeatureNeuronsInRam or self.databaseNetworkObject.inferenceMode)):
		saveTensor(self.featureNeurons, getObservedColumnFolder(self.conceptIndex), getObservedColumnFeatureNeuronsFileBaseName())

def loadObservedColumnSourceFeatureConnectionsTensor(databaseNetworkObject, conceptIndex, sourceFeatureIndex, targetDevice, ensureCurrentSizeOnLoad=False):
	connectionsFolder = getObservedColumnFeatureConnectionsFolder(conceptIndex)
	fileBaseName = getObservedColumnSourceFeatureConnectionsFileBaseName(sourceFeatureIndex)
	tensorName = f"observedColumn.featureConnectionsBySourceFeature[{conceptIndex}][{sourceFeatureIndex}]"
	if(trainVerifyConnectionNonexistentAcrossBranchesOptimisation2):
		import GIAANNcmn_branchVerificationStorage
		tensor = adjustPropertyDimensions(databaseNetworkObject.inferenceMode, GIAANNcmn_branchVerificationStorage.loadSource(conceptIndex, sourceFeatureIndex, targetDevice), tensorName)
	else:
		tensor = adjustPropertyDimensions(databaseNetworkObject.inferenceMode, loadTensor(connectionsFolder, fileBaseName, targetDevice=targetDevice), tensorName)
	tensor = adjustBranchDimensions(tensor, tensorName, expectedRank=5)
	if(debugLimitFeatures):
		tensor = GIAANNcmn_debug.applyDebugLimitFeatureConnectionsSourceTensor(tensor, databaseNetworkObject.c, databaseNetworkObject.f, tensorName)
	if(trainContinuouslyPruneLowConnections and databaseNetworkObject.inferenceMode):
		import GIAANNcmn_trainPruneLowConnections
		tensor = GIAANNcmn_trainPruneLowConnections.calibratePrunedSource(tensor)
	if(ensureCurrentSizeOnLoad):
		tensor = ensureFeatureConnectionsSourceTensorCurrentSize(tensor, databaseNetworkObject.c, databaseNetworkObject.f, tensorName)
	return tensor

def loadObservedColumnFeatureNeuronsTensor(databaseNetworkObject, conceptIndex, targetDevice=None, ensureCurrentSizeOnLoad=False):
	featureNeuronsFilePath = os.path.join(getObservedColumnFolder(conceptIndex), getObservedColumnFeatureNeuronsFileBaseName() + pytorchTensorFileExtension)
	tensorName = f"observedColumn.featureNeurons[{conceptIndex}]"
	if(not pathExists(featureNeuronsFilePath)):
		raise RuntimeError(f"loadObservedColumnFeatureNeuronsTensor error: missing feature neurons tensor for conceptIndex {conceptIndex}")
	featureNeuronTargetDevice = targetDevice if targetDevice is not None else deviceDatabase
	tensor = adjustPropertyDimensions(databaseNetworkObject.inferenceMode, loadTensor(getObservedColumnFolder(conceptIndex), getObservedColumnFeatureNeuronsFileBaseName(), targetDevice=featureNeuronTargetDevice), tensorName)
	tensor = adjustBranchDimensions(tensor, tensorName, expectedRank=4)
	if(debugLimitFeatures):
		tensor = GIAANNcmn_count.applyDebugLimitFeatureNeuronsTensor(tensor, databaseNetworkObject.f, tensorName)
	if(ensureCurrentSizeOnLoad):
		tensor = ensureFeatureNeuronsTensorCurrentSize(tensor, databaseNetworkObject.f, tensorName)
	return tensor

def saveObservedColumnSourceFeatureConnectionsTensor(conceptIndex, sourceFeatureIndex, tensor):
	if(trainVerifyConnectionNonexistentAcrossBranchesOptimisation2):
		raise RuntimeError(branchVerifyPackedInvalid)
	connectionsFolder = getObservedColumnFeatureConnectionsFolder(conceptIndex)
	fileBaseName = getObservedColumnSourceFeatureConnectionsFileBaseName(sourceFeatureIndex)
	filePath = os.path.join(connectionsFolder, fileBaseName + pytorchTensorFileExtension)
	if(tensor is None):
		raise RuntimeError("saveObservedColumnSourceFeatureConnectionsTensor error: tensor is None")
	if(tensor.is_sparse):
		tensor = tensor.coalesce()
		tensorNNZ = tensor._nnz()
	else:
		tensorNNZ = int(pt.count_nonzero(tensor).item())
	if(tensorNNZ > 0):
		saveTensor(tensor, connectionsFolder, fileBaseName)
	else:
		if(pathExists(filePath)):
			os.remove(filePath)
	return

def observedColumnLoadFromDisk(cls, databaseNetworkObject, conceptIndex, lemma, i, targetDevice=None, loadAllSourceFeatures=False, resizeFeatureTensorsToCurrentSize=False, loadFeatureNeurons=True):
	"""
	Load the observed column data from disk.
	"""
	validateObservedColumnStorageFormat(conceptIndex)
	metadataFile = getObservedColumnMetadataFile(conceptIndex)
	with open(metadataFile, 'rb') as f:
		data = pickle.load(f)
	instance = cls(databaseNetworkObject, conceptIndex, lemma, i)
	if((not (storeDatabaseGlobalFeatureNeuronsInRam or databaseNetworkObject.inferenceMode)) and (not loadFeatureNeurons) and hasattr(instance, "featureNeurons")):
		del instance.featureNeurons
	if(data.get('featureConnectionsFormat') != observedColumnFeatureConnectionsFormat):
		raise RuntimeError(f"Unsupported observed column connection storage format for conceptIndex={conceptIndex}. Clear and rebuild the database.")
	instance.savedMetadataSignature = generateObservedColumnMetadataSignature(data)
	if(trainStoreFeatureMapsGlobally):
		instance.featureWordToIndex = databaseNetworkObject.conceptFeaturesDict
		instance.featureIndexToWord = databaseNetworkObject.conceptFeaturesIndexToWordDict
		instance.nextFeatureIndex = len(databaseNetworkObject.conceptFeaturesDict) - 1
	else:
		instance.featureWordToIndex = data['featureWordToIndex']
		instance.featureIndexToWord = data['featureIndexToWord']
		instance.nextFeatureIndex = data['nextFeatureIndex']
		if(debugLimitFeatures):
			instance.featureWordToIndex, instance.featureIndexToWord = GIAANNcmn_debug.applyDebugLimitFeatureIndexMaps(instance.featureWordToIndex, instance.featureIndexToWord, databaseNetworkObject.f, f"observedColumn.featureIndexMaps[{conceptIndex}]")
			if(instance.nextFeatureIndex < 0):
				raise RuntimeError("observedColumnLoadFromDisk error: nextFeatureIndex < 0")
			if(instance.nextFeatureIndex > databaseNetworkObject.f):
				instance.nextFeatureIndex = databaseNetworkObject.f
	if((not (storeDatabaseGlobalFeatureNeuronsInRam or databaseNetworkObject.inferenceMode)) and loadFeatureNeurons):
		instance.featureNeurons = loadObservedColumnFeatureNeuronsTensor(databaseNetworkObject, conceptIndex, targetDevice=targetDevice, ensureCurrentSizeOnLoad=resizeFeatureTensorsToCurrentSize)
	if(loadAllSourceFeatures):
		sourceFeatureIndices = listObservedColumnSourceFeatureIndices(conceptIndex)
		loadTargetDevice = targetDevice if targetDevice is not None else deviceDatabase
		instance.loadRequiredSourceFeatureConnections(sourceFeatureIndices, loadTargetDevice, createMissing=False, ensureCurrentSizeOnLoad=resizeFeatureTensorsToCurrentSize)
	if(auxiliaryNeurons and auxiliaryNeuronsSimilar):
		import GIAANNnlp_auxiliaryNeuronsSimilarWords
		GIAANNnlp_auxiliaryNeuronsSimilarWords.loadObservedColumnAuxiliaryConnectionsFromDisk(instance, targetDevice=targetDevice, loadAllSourceFeatures=loadAllSourceFeatures, resizeFeatureTensorsToCurrentSize=resizeFeatureTensorsToCurrentSize)
	if(auxiliaryNeurons and auxiliaryNeuronsAuto):
		import GIAANNnlp_auxiliaryNeuronsAuto
		GIAANNnlp_auxiliaryNeuronsAuto.loadObservedColumnReverseConnectionsFromDisk(instance, targetDevice=targetDevice, loadAllTargetFeatures=loadAllSourceFeatures, resizeFeatureTensorsToCurrentSize=resizeFeatureTensorsToCurrentSize)
	return instance

def saveTensor(tensor, folderName, fileName):
	fileIOTensor = tensor
	if(fileIOTensor.device != deviceFileIO):
		fileIOTensor = fileIOTensor.to(deviceFileIO)
	pt.save(fileIOTensor, os.path.join(folderName, fileName+pytorchTensorFileExtension))
	return

def loadTensor(folderName, fileName, targetDevice=None):
	loadDevice = targetDevice if targetDevice is not None else deviceSparse
	tensorPath = os.path.join(folderName, fileName+pytorchTensorFileExtension)
	tensor = pt.load(tensorPath, map_location=deviceFileIO)
	if(tensor.device != loadDevice):
		tensor = tensor.to(loadDevice)
	return tensor
