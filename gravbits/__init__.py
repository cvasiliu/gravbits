"""gravbits: self-learning gravity wells for multichannel telemetry.

Points attract like masses; recurring joint states become wells; each time step is scored
by its code length (bits) under the wells learned so far.
"""

from gravbits.detector import Detector
from gravbits.gravity import gravity, nearest
from gravbits.online import OnlineGravity

__all__ = ["Detector", "OnlineGravity", "gravity", "nearest"]
