"""GIAANNcmn_trainRandomSegmentConnections.py

# Author:
Richard Bruce Baxter - Copyright (c) 2024-2026 BAI Research Pty Ltd (bairesearch.com.au)

# License:
MIT License

# Installation:
see GIAANNcmn_main.py

# Usage:
see GIAANNcmn_main.py

# Description:
GIA ANN common train Random Segment Connections

Sample individual segment updates before training merges repeated occurrences.
"""

from GIAANNcmn_globalDefs import *


def sampleSparse(connections, segmentDimension):
	if(trainRandomSegmentConnectionLearning):
		if(not arrayIndexSegmentFirst <= segmentDimension < connections.sparse_dim() or connections.size(segmentDimension) != arrayNumberOfSegments):
			raise ValueError(trainRandomSegmentInvalidDimension)
		# Fused packets can contain duplicate coordinates. Each occurrence gets its own draw.
		indices = connections._indices()
		keep = retainedConnections(indices[segmentDimension])
		connections = pt.sparse_coo_tensor(indices[:, keep], connections._values()[keep], connections.size(), is_coalesced=connections.is_coalesced())
	return connections


def sampleDense(connections, segmentMask):
	if(trainRandomSegmentConnectionLearning):
		if(connections.size(trainRandomSegmentConnectionDimension) != arrayNumberOfSegments or connections.shape != segmentMask.shape):
			raise ValueError(trainRandomSegmentInvalidDimension)
		active = connections.nonzero(as_tuple=True)
		drop = ~retainedConnections(active[trainRandomSegmentConnectionDimension])
		removed = tuple(axis[drop] for axis in active)
		connections[removed] = trainRandomSegmentInactive
		segmentMask = segmentMask.clone()
		segmentMask[removed] = False
	return connections, segmentMask


def retainedConnections(segments):
	keep = None
	if(trainRandomSegmentConnectionLearning):
		keep = (segments == trainRandomSegmentDirectIndex) | (pt.rand(segments.shape, device=segments.device) >= trainRandomSegmentConnectionLearningSparsity)
	return keep
