"""The drone's camera: one close-up image of each candidate landing site.

capture_site(client, vehicle, drone_xyz, drone_yaw, target_xyz, half_width)
aims the drone's front camera at a point (the pad's top centre), sets the
field of view so a square of half-width `half_width` around it fits, and
returns the image as PNG bytes. caption(png, text) writes a label in the
image's corner, so the model can tell which site an image shows.

Frames: positions are in Scenic's frame (metres, z up). The drone faces its
Scenic yaw (radians, counter-clockwise; 0 faces +y). simSetCameraPose takes
the camera's pose relative to the vehicle body (x forward, y right, z down).

Resolution comes from CameraDefaults in config/one_drone_settings.json
(1280x720). Note: a per-vehicle "Cameras" entry for front_center crashes
Blocks 1.8.1 at startup (PawnSimApi::createCamerasFromSettings).
"""

import io
import math

import airsim
from PIL import Image, ImageDraw, ImageFont

CAMERA = "front_center"


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def fov_for(dist, half_width):
    """Horizontal field of view (degrees) that fits half_width either side of a
    target dist away, clamped to 15-100 degrees. Shared with scene_render."""
    return max(15.0, min(100.0, math.degrees(2 * math.atan(half_width / dist))))


def aim(drone_xyz, drone_yaw, target_xyz):
    """(yaw, pitch) in radians of the camera, relative to the body, to look at target."""
    dx = target_xyz[0] - drone_xyz[0]
    dy = target_xyz[1] - drone_xyz[1]
    dz = target_xyz[2] - drone_xyz[2]
    forward = -math.sin(drone_yaw) * dx + math.cos(drone_yaw) * dy
    right = math.cos(drone_yaw) * dx + math.sin(drone_yaw) * dy
    yaw = math.atan2(right, forward)                    # positive: to the right
    pitch = math.atan2(dz, math.hypot(forward, right))  # negative: looking down
    return yaw, pitch


def capture_site(client, vehicle, drone_xyz, drone_yaw, target_xyz, half_width):
    """PNG bytes of the front camera aimed at target, zoomed to fit half_width around it."""
    yaw, pitch = aim(drone_xyz, drone_yaw, target_xyz)
    fov = fov_for(math.dist(drone_xyz, target_xyz), half_width)
    client.simSetCameraFov(CAMERA, fov, vehicle_name=vehicle)
    client.simSetCameraPose(CAMERA, airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                airsim.to_quaternion(pitch, 0, yaw)),
                            vehicle_name=vehicle)
    request = airsim.ImageRequest(CAMERA, airsim.ImageType.Scene, False, True)
    response = client.simGetImages([request], vehicle_name=vehicle)[0]
    return bytes(response.image_data_uint8)


def reset(client, vehicle):
    """Point the camera straight ahead again, at the default field of view."""
    client.simSetCameraFov(CAMERA, 90, vehicle_name=vehicle)
    client.simSetCameraPose(CAMERA, airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                airsim.to_quaternion(0, 0, 0)),
                            vehicle_name=vehicle)


def caption(png, text):
    """The image with `text` in a dark box in its top-left corner."""
    img = Image.open(io.BytesIO(png)).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _font(max(18, img.height // 18))
    box = draw.textbbox((12, 10), text, font=font)
    draw.rectangle((box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6), fill=(0, 0, 0))
    draw.text((12, 10), text, fill=(255, 255, 255), font=font)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
