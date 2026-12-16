"""GIAANNcmn_trainPruneLowConnections.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common train Prune Low Connections

Budget delayed connections by the number of trained immediate transitions.

"""

from GIAANNcmn_globalDefs import *

if(trainContinuouslyPruneLowConnections):
	import numpy as np


def pruneDatabase(database):
	if(trainContinuouslyPruneLowConnections):
		if(database.inferenceMode or database.c < trainPruneLowConnectionsOne or database.f < trainPruneLowConnectionsOne):
			raise RuntimeError(trainPruneLowConnectionsInvalidState)
		if(storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
			if(not database.observedColumnsRAMLoaded or database.observedColumnsDictRAM is None):
				raise RuntimeError(trainPruneLowConnectionsInvalidState)
			if(optimiseTrainSequenceBatch):
				import GIAANNcmn_trainSequenceBatch
				GIAANNcmn_trainSequenceBatch.flushDatabase(database)
			columns = database.observedColumnsDictRAM.values()
		else:
			import GIAANNcmn_databaseNetworkFiles
			# Include persisted columns that were not touched during this training run.
			conceptIndices = GIAANNcmn_databaseNetworkFiles.listPersistedObservedColumnConceptIndices()
			columns = diskColumns(database, conceptIndices)
		events, budget, localMinimum, columnMinimum = contextBudget(columns)
		if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam and localMinimum == trainPruneLowConnectionsZero and columnMinimum == trainPruneLowConnectionsZero):
			print(trainPruneLowConnectionsWithinBudget.format(events=events, budget=budget))
		else:
			if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
				columns = diskColumns(database, conceptIndices)
			total = trainPruneLowConnectionsZero
			removed = trainPruneLowConnectionsZero
			for column in columns:
				columnTotal, columnRemoved = pruneColumn(column, localMinimum, columnMinimum)
				total += columnTotal
				removed += columnRemoved
				del column
			print(trainPruneLowConnectionsSummary.format(removed=removed, total=total, events=events, budget=budget, localMinimum=localMinimum, columnMinimum=columnMinimum))
	return


def diskColumns(database, conceptIndices):
	if(trainContinuouslyPruneLowConnections and not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
		from GIAANNcmn_databaseNetworkObservedColumn import ObservedColumn
		for i, conceptIndex in enumerate(conceptIndices):
			if(not trainPruneLowConnectionsZero <= conceptIndex < database.c):
				raise RuntimeError(trainPruneLowConnectionsInvalidState)
			lemma = database.conceptColumnsList[conceptIndex]
			yield ObservedColumn.loadFromDisk(database, conceptIndex, lemma, i, targetDevice=deviceDatabase, loadAllSourceFeatures=True, loadFeatureNeurons=False)
	return


def contextBudget(columns):
	result = None
	if(trainContinuouslyPruneLowConnections):
		# Include rows loaded from previous runs. Immediate strengths are never pruned.
		events = trainPruneLowConnectionsZero
		localCounts = {}
		columnCounts = {}
		for column in columns:
			events += accumulateColumnCounts(column, localCounts, columnCounts)
			del column
		# Give the shorter feature delays priority over the longer column context.
		budget = math.floor(trainPruneLowConnectionsBudgetScale * math.sqrt(events))
		localMinimum = minimumSupport(localCounts, budget)
		remaining = max(trainPruneLowConnectionsZero, budget - sum(localCounts.values()))
		columnMinimum = minimumSupport(columnCounts, remaining)
		result = events, budget, localMinimum, columnMinimum
	return result


def accumulateColumnCounts(column, localCounts, columnCounts):
	events = None
	if(trainContinuouslyPruneLowConnections):
		events = trainPruneLowConnectionsZero
		data = columnConnections(column)
		if(data is not None):
			_, starts, indices, strengths = data
			segments = indices[:, trainPruneLowConnectionsSegmentDimension]
			support = directSupport(segments, strengths, starts)
			events = int(support.sum())
			bins, groups = np.unique(support, return_inverse=True)
			local = np.add.reduceat((segments >= arrayNumberOfSegmentsColumnType) & (segments < arrayIndexSegmentSoma), starts)
			distant = np.add.reduceat(segments < arrayNumberOfSegmentsColumnType, starts)
			accumulateCounts(localCounts, bins, groups, local)
			accumulateCounts(columnCounts, bins, groups, distant)
	return events


def accumulateCounts(counts, bins, groups, sizes):
	if(trainContinuouslyPruneLowConnections):
		totals = np.bincount(groups, weights=sizes).astype(np.int64)
		for support, count in zip(bins.tolist(), totals.tolist(), strict=True):
			counts[support] = counts.get(support, trainPruneLowConnectionsZero) + count
	return


def minimumSupport(counts, budget):
	minimum = None
	if(trainContinuouslyPruneLowConnections):
		if(type(budget) is not int or budget < trainPruneLowConnectionsZero):
			raise ValueError(trainPruneLowConnectionsInvalidLimit)
		# Drop a complete tie group at the boundary so selection is independent of dictionary order.
		minimum = trainPruneLowConnectionsZero
		excess = sum(counts.values()) - budget
		for support in sorted(counts):
			if(excess <= trainPruneLowConnectionsZero):
				break
			minimum = support + trainPruneLowConnectionsOne
			excess -= counts[support]
	return minimum


def pruneColumn(column, localMinimum, columnMinimum):
	result = None
	if(trainContinuouslyPruneLowConnections):
		if(type(localMinimum) is not int or type(columnMinimum) is not int or min(localMinimum, columnMinimum) < trainPruneLowConnectionsZero):
			raise ValueError(trainPruneLowConnectionsInvalidLimit)
		total = trainPruneLowConnectionsZero
		removed = trainPruneLowConnectionsZero
		data = columnConnections(column)
		if(data is not None):
			features, starts, indices, strengths = data
			total = strengths.size
			segments = indices[:, trainPruneLowConnectionsSegmentDimension]
			support = directSupport(segments, strengths, starts)
			lengths = np.diff(np.append(starts, total))
			active = np.repeat(support, lengths)
			keep = (segments == arrayIndexSegmentSoma) | np.where(segments < arrayNumberOfSegmentsColumnType, active >= columnMinimum, active >= localMinimum)
			removed = total - np.count_nonzero(keep)
			if(removed):
				filterSources(column, features, starts, keep)
		result = total, removed
	return result


def directSupport(segments, strengths, starts):
	support = None
	if(trainContinuouslyPruneLowConnections):
		direct = np.where(segments == arrayIndexSegmentSoma, strengths, trainPruneLowConnectionsZero)
		sums = np.add.reduceat(direct, starts, dtype=np.float64)
		support = np.rint(sums / trainPruneLowConnectionsImmediateStrength).astype(np.int64)
		if(np.any(support < trainPruneLowConnectionsOne) or not np.allclose(sums, support * trainPruneLowConnectionsImmediateStrength)):
			raise RuntimeError(trainPruneLowConnectionsInvalidState)
	return support


def filterSources(column, features, starts, keep):
	if(trainContinuouslyPruneLowConnections):
		sources = column.featureConnectionsBySourceFeature
		ends = np.append(starts[trainPruneLowConnectionsOne:], keep.size)
		changedRows = np.flatnonzero(~np.logical_and.reduceat(keep, starts))
		for row in changedRows:
			feature = features[row]
			source = sources[feature]
			mask = keep[starts[row]:ends[row]]
			# Copy survivors in canonical order so the original storage can be released.
			if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
				source.entries = source.entries[mask]
			else:
				source = source.coalesce()
				mask = pt.from_numpy(mask)
				sources[feature] = pt.sparse_coo_tensor(source.indices()[:, mask].contiguous(), source.values()[mask], source.shape, is_coalesced=True)
		if(not storeDatabaseFeatureConnectionsAndColumnFeatureNeuronsInRam):
			# Leave neuron tensors, column metadata and untouched source files intact.
			column.saveLoadedSourceFeatureConnectionsToDisk([features[row] for row in changedRows])
	return


def columnConnections(column):
	result = None
	if(trainContinuouslyPruneLowConnections):
		if(column.featureConnectionsBySourceFeature is None):
			raise RuntimeError(trainPruneLowConnectionsInvalidState)
		features = []
		indexParts = []
		strengthParts = []
		for feature, source in column.featureConnectionsBySourceFeature.items():
			if(len(source.shape) != trainPruneLowConnectionsRank or source.shape[:trainPruneLowConnectionsSegmentDimension] != (arrayNumberOfPropertiesTrain, multipleDendriticBranchesNumber) or source.shape[trainPruneLowConnectionsSegmentDimension] != arrayNumberOfSegments):
				raise RuntimeError(trainPruneLowConnectionsInvalidState)
			if(optimisationStoreDatabaseResidentCoordinatesAsInt32):
				indices = source.entries[databaseResidentPackedIndicesFieldName]
				strengths = source.entries[databaseResidentPackedValuesFieldName]
			else:
				source = source.coalesce()
				indices = source.indices().numpy().T
				strengths = source.values().numpy()
			if(strengths.size):
				features.append(feature)
				indexParts.append(indices)
				strengthParts.append(strengths)
		if(features):
			# Group reductions by source without materialising the whole network.
			sizes = np.fromiter((part.size for part in strengthParts), dtype=np.intp)
			starts = sizes.cumsum() - sizes
			indices = np.concatenate(indexParts)
			strengths = np.concatenate(strengthParts)
			segments = indices[:, trainPruneLowConnectionsSegmentDimension]
			if(segments.shape != strengths.shape or segments.min() < arrayIndexSegmentFirst or segments.max() > arrayIndexSegmentSoma or not np.isfinite(strengths).all() or np.any(strengths < trainPruneLowConnectionsZero)):
				raise RuntimeError(trainPruneLowConnectionsInvalidState)
			result = features, starts, indices, strengths
	return result


def calibratePrunedSource(tensor):
	result = tensor
	if(trainContinuouslyPruneLowConnections):
		if(tensor.layout != pt.sparse_coo or len(tensor.shape) != trainPruneLowConnectionsRank or tensor.shape[trainPruneLowConnectionsSegmentDimension] != arrayNumberOfSegments):
			raise RuntimeError(trainPruneLowConnectionsInvalidState)
		source = tensor.coalesce()
		indices = source.indices()
		segments = indices[trainPruneLowConnectionsSegmentDimension]
		strength = indices[trainPruneLowConnectionsPropertyDimension] == arrayIndexPropertiesStrengthIndexInference
		# The benchmark trains every complete source with column context. A pruned row retains the original soma counts.
		if(source._nnz() and not pt.any(strength & (segments < arrayNumberOfSegmentsColumnType))):
			local = strength & (segments < arrayIndexSegmentSoma)
			if(pt.any(local)):
				immediate = strength & (segments == arrayIndexSegmentSoma)
				support = source.values()[immediate].sum(dtype=pt.float64).item() / trainPruneLowConnectionsImmediateStrength
				if(not math.isfinite(support) or support < trainPruneLowConnectionsOne):
					raise RuntimeError(trainPruneLowConnectionsInvalidState)
				gain = max(trainPruneLowConnectionsOne, trainPruneLowConnectionsCalibrationSupport / support) ** trainPruneLowConnectionsCalibrationExponent
				# Apply only to a fresh inference copy. Neither training nor a later reload can compound the gain.
				result = source.clone()
				result.values()[local] *= gain
	return result
