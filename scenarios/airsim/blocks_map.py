"""Stage the Blocks map for a scene: strip it to its floor, and aim the view camera.

place_view_camera(client, eye, target) moves the viewport's camera. It only
shows in the Blocks window when Blocks runs in AirSim's Manual view mode
(scripts/start_blocks_windows.sh --fixed-view); otherwise AirSim's chase
camera moves it back after the drone every frame.

Strip the Blocks map down to its floor, so a scene shows only what Scenic spawns.

clear_map(client) destroys the map's own objects in the running AirSim: the
stacked cubes (TemplateCube*), cylinders, the cone and the orange ball. The
floor (Ground*), sky, lights, cameras and vehicles stay. Objects Scenic spawns
are named "None<hash>" by PR #488's simulator, so they never match.

The change lasts until Blocks restarts. It is idempotent: once the map is
clear, a call finds nothing to remove.
"""

import math
import re

import airsim

from scenic.core.vectors import Vector
from scenic.simulators.airsim.utils import scenicToAirsimLocation

MAP_CLUTTER = re.compile(r"^(TemplateCube|Cylinder|Cone|OrangeBall)")


def clear_map(client):
    """Destroy the map's clutter. Returns the number of objects removed."""
    removed = 0
    for name in client.simListSceneObjects():
        if MAP_CLUTTER.match(name) and client.simDestroyObject(name):
            removed += 1
    return removed


def place_view_camera(client, eye, target):
    """Put the viewport camera (ExternalCamera) at `eye`, looking at `target`.

    Both are (x, y, z) in Scenic's frame for centred objects (the pads' frame).
    Returns True if AirSim accepted the pose.
    """
    e = scenicToAirsimLocation(Vector(*eye))      # NED: x north, y east, z down
    t = scenicToAirsimLocation(Vector(*target))
    dx, dy, dz = t.x_val - e.x_val, t.y_val - e.y_val, t.z_val - e.z_val
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))  # negative: looking down
    pose = airsim.Pose(e, airsim.to_quaternion(pitch, 0, yaw))
    return client.simSetObjectPose("ExternalCamera", pose, teleport=True)
