"""Render a generated scene's site photos without AirSim.

site_images(scene) returns {site id: captioned PNG bytes}: one close-up per
landing site, taken as the scenario's behaviour takes them in AirSim. The
drone hovers at cruise altitude above its start, the camera is aimed at the
pad's top centre, and the field of view frames the pad plus the scene's
cameraMargin. The images match AirSim's look closely enough for the pilot's
task, not exactly. They show the same objects, sizes, colours and textures
(signs, helipad, stripes), lit by one sun with shadows on the floor.

How objects are drawn, matching what PR #488 spawns in Blocks:
- Every object is turned 90 degrees (AIRSIM_AXES_SWAP in the scenario), so a
  box's x-extent is its Scenic length and its y-extent its width.
- Assets: "Cube" (a box), "Sphere" (an ellipsoid), "Cone" (base down) and
  "Cylinder", each filling its width x length x height.
- AirSimPreExisting objects (a holed pad's virtual site box) and the drone are
  never spawned, so they are not drawn.
- A texture spec (dressing.render) covers every face whole. The top face
  shows it turned 90 degrees counter-clockwise, as Blocks does.
- Untextured objects get Blocks' default grey.

A small z-buffered triangle rasterizer in numpy draws the scene at
SUPERSAMPLE x the output size, then downsamples (anti-aliasing).
"""

import io
import math

import numpy as np
from PIL import Image

import camera
import dressing

WIDTH, HEIGHT = 1280, 720          # as CameraDefaults in config/one_drone_settings.json
SUPERSAMPLE = 2
NEAR = 0.05                        # m: near clipping plane

SUN = np.array([-0.6, 0.3, 1.1])   # towards the sun: from the west and north, high
SUN = SUN / np.linalg.norm(SUN)
AMBIENT, DIFFUSE = 0.35, 0.85
# Textured surfaces (AirSim's texture material) stay bright in the shade, so
# a sign facing away from the sun is still easy to read.
TEX_AMBIENT, TEX_DIFFUSE = 0.8, 0.3
DEFAULT_ALBEDO = np.array([150, 155, 162]) / 255   # Blocks' default material
FLOOR_RGB = np.array([192, 196, 203]) / 255
SKY_RGB = np.array([200, 204, 210]) / 255
SHADOW_TINT = np.array([0.55, 0.62, 0.8])          # floor colour multiplier in shadow


# ------------------------------------------------------------------ meshes
# A mesh is a list of triangles (verts 3x3 world, uv 3x2, normals 3x3, face)
# where face is "top" or "side" (which texture orientation applies).


def _shade(normals, textured=False):
    ambient, diffuse = (TEX_AMBIENT, TEX_DIFFUSE) if textured else (AMBIENT, DIFFUSE)
    return np.minimum(ambient + diffuse * np.clip(normals @ SUN, 0, None), 1.0)


def _box(hx, hy, hz):
    """Triangles of an axis-aligned box centred on the origin."""
    tris = []

    def quad(corners, uvs, normal, face):
        c, t = np.array(corners, float), np.array(uvs, float)
        n = np.tile(normal, (3, 1)).astype(float)
        tris.append((c[[0, 1, 2]], t[[0, 1, 2]], n, face))
        tris.append((c[[0, 2, 3]], t[[0, 2, 3]], n, face))

    # Top: texture u east (+x), v south (-y), as seen from above.
    quad([(-hx, hy, hz), (hx, hy, hz), (hx, -hy, hz), (-hx, -hy, hz)],
         [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, 1), "top")
    quad([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz)],
         [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, -1), "side")
    # Sides: u runs to the right for a viewer facing the face, v downwards.
    for n, right, half_n, half_r in (((0, -1, 0), (1, 0, 0), hy, hx),
                                     ((0, 1, 0), (-1, 0, 0), hy, hx),
                                     ((1, 0, 0), (0, 1, 0), hx, hy),
                                     ((-1, 0, 0), (0, -1, 0), hx, hy)):
        n, r = np.array(n), np.array(right)
        base = n * half_n
        quad([base - r * half_r + (0, 0, hz), base + r * half_r + (0, 0, hz),
              base + r * half_r - (0, 0, hz), base - r * half_r - (0, 0, hz)],
             [(0, 0), (1, 0), (1, 1), (0, 1)], n, "side")
    return tris


def _revolve(profile, hx, hy, segments=32):
    """Triangles of a surface of revolution about z. profile: (r, z, nr, nz)
    rings from top to bottom: r a fraction of the half extents hx, hy; z in
    metres; (nr, nz) the surface normal there."""
    tris = []
    angles = np.linspace(0, 2 * math.pi, segments + 1)
    for (r0, z0, nr0, nz0), (r1, z1, nr1, nz1), v0, v1 in zip(
            profile, profile[1:], np.linspace(0, 1, len(profile))[:-1],
            np.linspace(0, 1, len(profile))[1:]):
        for i in range(segments):
            a, b = angles[i], angles[i + 1]
            pts, uvs, ns = [], [], []
            for ang, r, z, nr, nz, u, v in ((a, r0, z0, nr0, nz0, i / segments, v0),
                                            (b, r0, z0, nr0, nz0, (i + 1) / segments, v0),
                                            (b, r1, z1, nr1, nz1, (i + 1) / segments, v1),
                                            (a, r1, z1, nr1, nz1, i / segments, v1)):
                pts.append((r * hx * math.cos(ang), r * hy * math.sin(ang), z))
                uvs.append((u, v))
                n = np.array((nr * math.cos(ang), nr * math.sin(ang), nz))
                ns.append(n / (np.linalg.norm(n) or 1))
            p, t, n = np.array(pts), np.array(uvs), np.array(ns)
            for idx in ((0, 1, 2), (0, 2, 3)):
                tris.append((p[list(idx)], t[list(idx)], n[list(idx)], "side"))
    return tris


def _sphere(hx, hy, hz, rings=16):
    lat = np.linspace(math.pi / 2, -math.pi / 2, rings + 1)
    return _revolve([(math.cos(t), hz * math.sin(t), math.cos(t), math.sin(t)) for t in lat], hx, hy)


def _cone(hx, hy, hz):
    slope = max(hx, hy) / (2 * hz)          # side normal: (1, slope) in (r, z)
    return _revolve([(0, hz, 1, slope), (1, -hz, 1, slope), (0, -hz, 0, -1)], hx, hy)


def _cylinder(hx, hy, hz):
    return _revolve([(0, hz, 0, 1), (1, hz, 0, 1), (1, hz, 1, 0), (1, -hz, 1, 0),
                     (1, -hz, 0, -1), (0, -hz, 0, -1)], hx, hy, segments=24)


MESHES = {"Cube": _box, "Sphere": _sphere, "Cone": _cone, "Cylinder": _cylinder}


def _drawn(scene, obj):
    return (obj is not scene.egoObject and type(obj).__name__ != "AirSimPreExisting"
            and getattr(obj, "assetName", None) in MESHES)


def _object_triangles(obj):
    """(world triangles, texture spec) of a scene object."""
    hx, hy, hz = obj.length / 2, obj.width / 2, obj.height / 2   # AIRSIM_AXES_SWAP
    c, s = math.cos(obj.yaw), math.sin(obj.yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    centre = np.array([obj.position.x, obj.position.y, obj.position.z])
    tris = [(v @ rot.T + centre, uv, n @ rot.T, face)
            for v, uv, n, face in MESHES[obj.assetName](hx, hy, hz)]
    return tris, getattr(obj, "texture", None)


_TEXTURES = {}


def _texture(spec):
    """(side texture, top texture) of a spec as float arrays (rows, cols, 3)."""
    if spec not in _TEXTURES:
        img = dressing.render(spec).convert("RGB")
        _TEXTURES[spec] = (np.asarray(img, float) / 255,
                           np.asarray(img.rotate(90, expand=True), float) / 255)
    return _TEXTURES[spec]


# ------------------------------------------------------------------ camera


class _Camera:
    def __init__(self, eye, target, hfov_deg, width, height):
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, (0, 0, 1))
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.w, self.h = width, height
        self.focal = (width / 2) / math.tan(math.radians(hfov_deg) / 2)

    def to_camera(self, pts):
        d = pts - self.eye
        return np.stack([d @ self.r, d @ self.u, d @ self.f], axis=-1)

    def to_screen(self, cam):
        return np.stack([self.w / 2 + self.focal * cam[:, 0] / cam[:, 2],
                         self.h / 2 - self.focal * cam[:, 1] / cam[:, 2]], axis=-1)


def _clip(cam, attrs):
    """Clip a triangle (camera space) at the near plane; returns a polygon."""
    out_c, out_a = [], []
    n = len(cam)
    for i in range(n):
        p, q, pa, qa = cam[i], cam[(i + 1) % n], attrs[i], attrs[(i + 1) % n]
        if p[2] >= NEAR:
            out_c.append(p); out_a.append(pa)
        if (p[2] >= NEAR) != (q[2] >= NEAR):
            t = (NEAR - p[2]) / (q[2] - p[2])
            out_c.append(p + t * (q - p)); out_a.append(pa + t * (qa - pa))
    return np.array(out_c), np.array(out_a)


class _Canvas:
    def __init__(self, cam):
        self.cam = cam
        self.invz = np.zeros((cam.h, cam.w))
        self.rgb = np.empty((cam.h, cam.w, 3))
        self.is_floor = np.zeros((cam.h, cam.w), bool)
        self.shadow = np.zeros((cam.h, cam.w), bool)

    def floor(self, floor_z):
        """Floor plane (and sky above the horizon), per pixel."""
        cam = self.cam
        xs = (np.arange(cam.w) + 0.5 - cam.w / 2) / cam.focal
        ys = (cam.h / 2 - np.arange(cam.h) - 0.5) / cam.focal
        dz = cam.f[2] + xs[None, :] * cam.r[2] + ys[:, None] * cam.u[2]  # ray z, per unit depth
        hit = dz < -1e-6
        depth = np.where(hit, (floor_z - cam.eye[2]) / np.where(hit, dz, -1), np.inf)
        self.is_floor = hit
        self.invz = np.where(hit, 1 / depth, 0)
        self.rgb[:] = SKY_RGB
        self.rgb[hit] = FLOOR_RGB * _shade(np.array([0, 0, 1.0]))

    def _pixels(self, scr):
        x0 = max(int(math.floor(scr[:, 0].min())), 0)
        x1 = min(int(math.ceil(scr[:, 0].max())), self.cam.w - 1)
        y0 = max(int(math.floor(scr[:, 1].min())), 0)
        y1 = min(int(math.ceil(scr[:, 1].max())), self.cam.h - 1)
        if x0 > x1 or y0 > y1:
            return None
        py, px = np.mgrid[y0:y1 + 1, x0:x1 + 1] + 0.5
        (ax, ay), (bx, by), (cx, cy) = scr
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            return None
        w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
        w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            return None
        return (slice(y0, y1 + 1), slice(x0, x1 + 1)), inside, np.stack([w0, w1, w2], -1)

    def triangle(self, verts, uv, normals, colour=None, tex=None):
        """Draw a world triangle, flat colour (rgb 0..1) or textured."""
        cam = self.cam
        attrs = np.hstack([uv, _shade(normals, tex is not None)[:, None]])
        c, a = _clip(cam.to_camera(verts), attrs)
        if len(c) < 3:
            return
        scr = cam.to_screen(c)
        invz = 1 / c[:, 2]
        for i in range(1, len(c) - 1):
            idx = [0, i, i + 1]
            px = self._pixels(scr[idx])
            if px is None:
                continue
            region, inside, w = px
            iz = w @ invz[idx]
            draw = inside & (iz > self.invz[region])
            if not draw.any():
                continue
            wz = w[draw] * invz[idx]                  # perspective-correct weights
            wz /= wz.sum(-1, keepdims=True)
            attr = wz @ a[idx]
            shade = attr[:, 2:3]
            if tex is None:
                rgb = colour * shade
            else:
                th, tw = tex.shape[:2]
                tu = np.clip((attr[:, 0] % 1.0001) * tw, 0, tw - 1).astype(int)
                tv = np.clip(attr[:, 1] * th, 0, th - 1).astype(int)
                rgb = tex[tv, tu] * shade
            sub_rgb, sub_z, sub_f = self.rgb[region], self.invz[region], self.is_floor[region]
            sub_rgb[draw] = np.clip(rgb, 0, 1)
            sub_z[draw] = iz[draw]
            sub_f[draw] = False

    def shadow_triangle(self, verts, floor_z):
        """Mark the floor pixels in the shadow a world triangle casts on the floor."""
        above = np.maximum(verts[:, 2] - floor_z, 0)
        flat = verts - SUN[None, :] * (above / SUN[2])[:, None]
        flat[:, 2] = floor_z
        c, _ = _clip(self.cam.to_camera(flat), np.zeros((3, 1)))
        if len(c) < 3:
            return
        scr = self.cam.to_screen(c)
        for i in range(1, len(c) - 1):
            px = self._pixels(scr[[0, i, i + 1]])
            if px is not None:
                region, inside, _ = px
                self.shadow[region] |= inside

    def finish(self):
        self.rgb[self.is_floor & self.shadow] *= SHADOW_TINT
        return Image.fromarray((np.clip(self.rgb, 0, 1) * 255).astype(np.uint8))


# ------------------------------------------------------------------ public


def render_view(scene, eye, target, hfov_deg, width=WIDTH, height=HEIGHT):
    """PIL image of the scene seen from eye towards target, horizontal FOV hfov_deg."""
    ss = SUPERSAMPLE
    cam = _Camera(eye, target, hfov_deg, width * ss, height * ss)
    canvas = _Canvas(cam)
    floor_z = scene.params["floorZ"]
    canvas.floor(floor_z)
    for obj in scene.objects:
        if not _drawn(scene, obj):
            continue
        tris, spec = _object_triangles(obj)
        side, top = _texture(spec) if spec else (None, None)
        for verts, uv, normals, face in tris:
            canvas.shadow_triangle(verts, floor_z)
            if spec:
                canvas.triangle(verts, uv, normals, tex=top if face == "top" else side)
            else:
                canvas.triangle(verts, uv, normals, colour=DEFAULT_ALBEDO)
    img = canvas.finish()
    return img.resize((width, height), Image.LANCZOS) if ss > 1 else img


def site_images(scene):
    """{site id: captioned PNG bytes}: the photo of each landing site that the
    scenario's behaviour would take in AirSim, rendered here instead."""
    ego = scene.egoObject
    floor_z = scene.params["floorZ"]
    eye = (ego.position.x, ego.position.y, floor_z + scene.params["cruiseAltitude"])
    margin = scene.params["cameraMargin"]
    shots = {}
    for pad in (o for o in scene.objects if getattr(o, "siteId", None)):
        target = (pad.position.x, pad.position.y, pad.position.z + pad.height / 2)
        fov = camera.fov_for(math.dist(eye, target), max(pad.width, pad.length) / 2 + margin)
        buf = io.BytesIO()
        render_view(scene, eye, target, fov).save(buf, format="PNG")
        shots[pad.siteId] = camera.caption(buf.getvalue(), f"Site {pad.siteId}")
    return shots
