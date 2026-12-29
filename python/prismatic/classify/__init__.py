"""Frame classification and setup grouping."""

from .frames import classify_frames, frame_features, TYPES
from .setup import group_setups

__all__ = ['classify_frames', 'frame_features', 'TYPES', 'group_setups']
