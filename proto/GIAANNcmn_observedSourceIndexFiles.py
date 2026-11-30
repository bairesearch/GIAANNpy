"""GIAANNcmn_observedSourceIndexFiles.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common observed Source Index Files

Build the read-only observed-source index shared by inference workers.

"""

import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from GIAANNcmn_globalDefs import *
import GIAANNcmn_databaseNetworkFiles as files
import GIAANNcmn_predictionBeamSearchObservedSources as observedSources


def prepareObservedSourceIndex(database=None):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		directory = Path(inferenceBeamSearchObservedSourceIndexDirectory)
		if(not directory.is_dir()):
			# Lock the existing database directory, so concurrent launches need no shared lock file.
			descriptor = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
			try:
				fcntl.flock(descriptor, fcntl.LOCK_EX)
				if(not directory.exists()):
					buildObservedSourceIndex(directory, database)
			finally:
				os.close(descriptor)
		if(not (directory / inferenceBeamSearchObservedSourceIndexFile).is_file()):
			raise RuntimeError(inferenceBeamSearchObservedSourceInvalidIndex)
		stamp = directory / inferenceWorkersObservedSourceCheckpointFile
		if(stamp.is_file() and json.loads(stamp.read_bytes()) != checkpointStamp()):
			raise RuntimeError(inferenceWorkersObservedSourceStaleIndex + str(directory))
	return


def buildObservedSourceIndex(directory, database):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		staging = directory.with_name(directory.name + inferenceWorkersObservedSourceBuildingSuffix)
		if(staging.is_symlink() or directory.is_symlink()):
			raise RuntimeError(inferenceWorkersObservedSourceInvalidBuild + str(staging))
		staging.mkdir(exist_ok=True)
		# A killed builder can leave its own partial arrays. Only reclaim our known build files.
		allowed = {name + inferenceBeamSearchObservedSourceArraySuffix for name in inferenceBeamSearchObservedSourceArrays}
		allowed.update((inferenceBeamSearchObservedSourceIndexFile, inferenceWorkersObservedSourceCheckpointFile))
		if(any(path.name not in allowed or path.is_symlink() or not path.is_file() for path in staging.iterdir())):
			raise RuntimeError(inferenceWorkersObservedSourceInvalidBuild + str(staging))
		threads = pt.get_num_threads()
		try:
			print(inferenceWorkersObservedSourceBuildLabel, directory, flush=True)
			pt.set_num_threads(inferenceChunksWorkerThreads)
			stamp = checkpointStamp()
			if(database is None):
				import GIAANNcmn_databaseNetwork
				database = GIAANNcmn_databaseNetwork.initialiseDatabaseNetwork(True)
			index = observedSources.SourceIndex(database, useMappedIndex=False)
			writeObservedSourceArrays(staging, index)
			if(checkpointStamp() != stamp):
				raise RuntimeError(inferenceWorkersObservedSourceStaleIndex + str(directory))
			(staging / inferenceWorkersObservedSourceCheckpointFile).write_text(json.dumps(stamp))
			(staging / inferenceBeamSearchObservedSourceIndexFile).write_text(json.dumps(index.indexManifest()))
			staging.rename(directory)
			print(inferenceWorkersObservedSourceReadyLabel, directory, flush=True)
		finally:
			pt.set_num_threads(threads)
			if(staging.exists()):
				shutil.rmtree(staging)
	return


def checkpointStamp():
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		# Native checkpoint saves rewrite both dictionaries, even when the vocabulary stays fixed.
		stamp = [Path(name).stat().st_mtime_ns for name in (conceptColumnsDictFile, conceptFeaturesDictFile)]
	return stamp


def writeObservedSourceArrays(directory, index):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		keys, counts, lex, rows, targets, strengths, pooledRows, pooledTargets, pooledStrengths = [directory / (name + inferenceBeamSearchObservedSourceArraySuffix) for name in inferenceBeamSearchObservedSourceArrays]
		for path, array in ((keys, index.keys), (counts, index.counts), (lex, index.lex)):
			np.save(path, array, allow_pickle=False)
		targetType = np.int32 if index.keys.size <= np.iinfo(np.int32).max else np.int64
		writeSparseRows(rows, targets, strengths, index.keys.size, targetType, storedSourceRows(index), directory)
		offsets, destinations, weights = [np.load(path, mmap_mode=inferenceBeamSearchObservedSourceMapMode, allow_pickle=False) for path in (rows, targets, strengths)]
		writeSparseRows(pooledRows, pooledTargets, pooledStrengths, index.database.f, targetType, pooledSourceRows(index.lex, offsets, destinations, weights), directory)
	return


def storedSourceRows(index):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		# Enumerate actual stored connections once per column, avoiding a file probe for every neuron.
		present = np.zeros(index.keys.size, dtype=bool)
		for column in files.listPersistedObservedColumnConceptIndices():
			features = np.asarray(files.listObservedColumnSourceFeatureIndices(column), dtype=np.int64)
			keys = index.encode(column, features)
			positions = index.keys.searchsorted(keys)
			inside = positions < index.keys.size
			positions = positions[inside]
			present[positions[index.keys[positions] == keys[inside]]] = True
		for ordinal in np.flatnonzero(present):
			column, feature = index.decode(int(ordinal))
			tensor = files.loadObservedColumnSourceFeatureConnectionsTensor(index.database, column, feature, inferenceContextLikelihoodDevice).coalesce()
			targets, strengths = index.nativeRow(ordinal, tensor)
			if(targets.size):
				yield ordinal, targets, strengths
	return


def pooledSourceRows(lex, offsets, destinations, weights):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		for token in range(inferenceBeamSearchOne, lex.size - inferenceBeamSearchOne):
			start, stop = offsets[lex[token:token + inferenceBeamSearchTwo]]
			if(start < stop):
				targets, strengths = observedSources.sumByCell([destinations[start:stop]], [weights[start:stop]])
				yield token, targets, strengths
	return


def writeSparseRows(rowFile, targetFile, strengthFile, rowCount, targetType, sourceRows, directory):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		offsets = np.zeros(rowCount + inferenceBeamSearchOne, dtype=np.int64)
		strengthType = None
		with tempfile.TemporaryFile(dir=directory) as targetStream, tempfile.TemporaryFile(dir=directory) as strengthStream:
			for row, targets, strengths in sourceRows:
				if(strengthType is None):
					strengthType = strengths.dtype
				if(strengths.dtype != strengthType or targets.shape != strengths.shape or not inferenceBeamSearchZero <= row < rowCount):
					raise RuntimeError(inferenceBeamSearchObservedSourceInvalidIndex)
				offsets[row + inferenceBeamSearchOne] = targets.size
				targetStream.write(np.ascontiguousarray(targets, dtype=targetType))
				strengthStream.write(np.ascontiguousarray(strengths))
			np.cumsum(offsets, out=offsets)
			np.save(rowFile, offsets, allow_pickle=False)
			saveStream(targetFile, targetStream, targetType, int(offsets[-inferenceBeamSearchOne]))
			saveStream(strengthFile, strengthStream, np.float64 if strengthType is None else strengthType, int(offsets[-inferenceBeamSearchOne]))
	return


def saveStream(path, stream, dtype, count):
	if(optimisationInferenceWorkersUseObservedSourceIndexDirectory):
		stream.flush()
		if(stream.tell() != count * np.dtype(dtype).itemsize):
			raise RuntimeError(inferenceBeamSearchObservedSourceInvalidIndex)
		if(count):
			array = np.memmap(stream, dtype=dtype, mode=inferenceBeamSearchObservedSourceMapMode, shape=(count,))
		else:
			array = np.empty(count, dtype=dtype)
		np.save(path, array, allow_pickle=False)
	return
