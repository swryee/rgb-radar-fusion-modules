"""Self-contained RGB/radar feature alignment and gated fusion modules."""
from .consistency_group_gate import ConsistencyGroupGate
from .reliable_spatial_align import ReliableSpatialAlign

__all__ = ["ConsistencyGroupGate", "ReliableSpatialAlign"]
