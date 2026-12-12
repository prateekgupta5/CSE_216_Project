"""Textures for scene objects: colours, signs and markings (used by the tricks).

A Scenic object asks for a texture with a `texture` property, a spec string:

    "solid:#00e000"                  one colour
    "sign:#bg:#fg:LINE 1|LINE 2"     a sign board: lines of text on a background
    "stripes:#ff6600"                diagonal stripes of a colour on white
    "helipad"                        white H in a circle on dark grey
    "helipad@x0,y0,x1,y1"            the part of the helipad image in that box
                                     (fractions 0..1 of the top view: x east,
                                     y down = south), for a holed pad's frame
                                     pieces, so together they show one marking

make_texture(spec) renders the PNG with PIL into the Windows AirSim folder
(Blocks runs on Windows and reads the file itself) and returns its Windows
path; apply_textures(client, objects) textures every spawned object that asks
for one, through AirSim's simSetObjectMaterialFromTexture. A texture covers
every face of a cube (the top face included), stretched to the face; top-view
textures (the helipad) are turned to show right on the top face (_top_face).
"""

import functools
import hashlib
import io
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

SIZE = 512


@functools.lru_cache(maxsize=1)
def texture_dir():
    """(WSL path, Windows path) of the folder textures are written to."""
    home = subprocess.run(["cmd.exe", "/c", "echo %USERPROFILE%"],
                          capture_output=True, text=True).stdout.strip()
    wsl_home = subprocess.run(["wslpath", home], capture_output=True, text=True).stdout.strip()
    path = os.path.join(wsl_home, "AirSim", "textures", "landing")
    os.makedirs(path, exist_ok=True)
    win = subprocess.run(["wslpath", "-w", path], capture_output=True, text=True).stdout.strip()
    return path, win


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _helipad():
    img = Image.new("RGB", (SIZE, SIZE), HELIPAD_GREY)
    d = ImageDraw.Draw(img)
    m = SIZE * 0.08
    d.ellipse((m, m, SIZE - m, SIZE - m), outline=(240, 240, 240), width=SIZE // 22)
    w, h = SIZE * 0.09, SIZE * 0.5
    x0, x1, y0 = SIZE * 0.32, SIZE * 0.68, (SIZE - h) / 2
    d.rectangle((x0 - w / 2, y0, x0 + w / 2, y0 + h), fill=(240, 240, 240))
    d.rectangle((x1 - w / 2, y0, x1 + w / 2, y0 + h), fill=(240, 240, 240))
    d.rectangle((x0, SIZE / 2 - w / 2, x1, SIZE / 2 + w / 2), fill=(240, 240, 240))
    return img


def _top_face(img):
    """Turn a top-view image (north up, east right) into the texture that shows it
    that way on a cube's top face. Measured in Blocks for objects spawned by
    PR #488: the top face shows its texture turned 90 degrees counter-clockwise
    (texture right -> north, texture down -> east), so pre-turn it clockwise."""
    return img.rotate(-90, expand=True)


def render(spec):
    """The PIL image for a texture spec."""
    kind, _, arg = spec.partition(":")
    if kind == "solid":
        return Image.new("RGB", (64, 64), arg)
    if kind == "stripes":
        img = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for i in range(-SIZE, SIZE, SIZE // 4):
            d.polygon([(i, 0), (i + SIZE // 8, 0), (i + SIZE // 8 + SIZE, SIZE), (i + SIZE, SIZE)], fill=arg)
        return img
    if kind == "sign":
        bg, fg, text = arg.split(":", 2)
        lines = text.split("|")
        img = Image.new("RGB", (2 * SIZE, SIZE), bg)   # boards are 2:1
        d = ImageDraw.Draw(img)
        size = int(SIZE * 0.7 / max(len(lines), 2))
        while size > 10:   # shrink until the widest line fits 90% of the board
            font = _font(size)
            if max(d.textlength(line, font=font) for line in lines) <= 0.9 * img.width:
                break
            size -= 4
        d.multiline_text((SIZE, SIZE // 2), "\n".join(lines), fill=fg, font=font,
                         anchor="mm", align="center", spacing=SIZE // 20)
        return img
    if spec == "helipad":
        return _top_face(_helipad())
    if spec.startswith("helipad@"):
        x0, y0, x1, y1 = (float(v) for v in spec[len("helipad@"):].split(","))
        part = _helipad().crop((round(x0 * SIZE), round(y0 * SIZE), round(x1 * SIZE), round(y1 * SIZE)))
        return _top_face(part)
    raise ValueError(f"unknown texture spec {spec!r}")


# Background colour of each texture kind (what most of the surface shows).
HELIPAD_GREY = "#3a3a3a"


def surface_colour(spec):
    """A "solid:" spec of the main colour of a surface textured with spec, for
    objects resting on it to blend in; None for an untextured surface (objects
    on it keep the same default material)."""
    if not spec:
        return None
    kind, _, arg = spec.partition(":")
    if kind == "solid":
        return spec
    if kind == "stripes":
        return "solid:#ffffff"
    if kind == "sign":
        return "solid:" + arg.split(":", 1)[0]
    if spec == "helipad" or spec.startswith("helipad@"):
        return "solid:" + HELIPAD_GREY
    raise ValueError(f"unknown texture spec {spec!r}")


def make_texture(spec):
    """Render spec to a PNG (once per spec) and return its Windows path."""
    wsl, win = texture_dir()
    buf = io.BytesIO()
    render(spec).save(buf, format="PNG")
    data = buf.getvalue()
    # Named by content, so a changed renderer never reuses a stale file.
    name = hashlib.sha1(data).hexdigest()[:16] + ".png"
    if not os.path.exists(os.path.join(wsl, name)):
        with open(os.path.join(wsl, name), "wb") as f:
            f.write(data)
    return win + "\\" + name


def apply_textures(client, objects):
    """Texture each spawned object with a `texture` spec. Returns how many were set."""
    done = 0
    for obj in objects:
        spec = getattr(obj, "texture", None)
        name = getattr(obj, "realObjName", None)
        if spec and name:
            if client.simSetObjectMaterialFromTexture(name, make_texture(spec)):
                done += 1
            else:
                print(f"could not texture {name} with {spec!r}")
    return done
