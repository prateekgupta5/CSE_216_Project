"""Landing-site selection glue for scenarios/airsim/llmLanding.scenic.

Builds the site report the pilots see, creates pilots by name, runs a pilot
and logs its decision, and says where the drone ended up. The pilots
themselves live in pilots/:

- pilots/pilot.py:        the Pilot interface (choose(report, images) -> Decision)
- pilots/rules_pilot.py:  RulesPilot interface; SafetyRules ("rules", the
                          oracle) and NearestPilot ("nearest", a baseline)
- pilots/ai_pilot.py:     AIPilot interface; OllamaPilot ("ai"), which asks
                          the model named in config/ai_pilot.json

Logs are kept in batches, one per process (one evaluate run or one scenic
run), started on its first decision:

    logs/.batchid           the next batch id, in ASCII (e.g. "3")
    logs/batch_<id>/
        logs.jsonl          one line per decision (run), in order
        run_<n>_<site>.png  the camera images run n was decided from

Runs are numbered from 1 within a batch. A log line names its batch, its run
and its images (file names in the batch's folder).
"""

import json
import math
import os
import time

from pilots.ai_pilot import OllamaPilot
from pilots.rules_pilot import NearestPilot, SafetyRules

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOG_DIR = os.path.join(ROOT, "logs")
BATCHID_PATH = os.path.join(LOG_DIR, ".batchid")

# Report fields a pilot that sees images does not get (report level "nav"):
# what the pads look like must come from the images.
SAFETY_FIELDS = ("pad_size_m", "debris_items_on_pad_surface", "center_hole_size_m")

# The reference rules: AI pilots are instructed with them, and every decision
# is scored against their choice (the optimal site).
ORACLE = SafetyRules()

PILOT_NAMES = ("ai", "rules", "nearest")


def make_pilot(name, ai_config=None):
    """A new pilot instance. Each AI pilot instance has its own chat."""
    if name == "ai":
        return OllamaPilot(ORACLE, config_path=ai_config)
    if name == "rules":
        return SafetyRules()
    if name == "nearest":
        return NearestPilot()
    raise ValueError(f"pilot must be one of {PILOT_NAMES}, not {name!r}")


# ---------------------------------------------------------------- site report


def landed_on(drone_xyz, sites, floor_z):
    """Where the drone ended up: a site id, "ground", or "none" (still airborne)."""
    x, y, z = drone_xyz
    for s in sites:
        hole = s.get("hole", 0)
        if (hole > DRONE_SIDE and abs(x - s["x"]) < hole / 2
                and abs(y - s["y"]) < hole / 2):
            continue  # fell into a hole wider than itself: not on the pad
        # (a drone over a hole narrower than itself rests on the rim: on the pad)
        top = s["z"] + s["height"] / 2
        if (abs(x - s["x"]) <= s["width"] / 2 + 0.3
                and abs(y - s["y"]) <= s["length"] / 2 + 0.3
                and abs(z - top) < 1.0):
            return s["id"]
    return "ground" if z - floor_z < 1.0 else "none"


DRONE_SIDE = 0.98  # m: SimpleFlight quadrotor footprint


# Filled in by the scenario's behaviour during a simulation; read by its records.
outcome = {}


def site_report(drone_xyz, sites, floor_z):
    """Build the report the pilots see, from physical (true) positions.

    drone_xyz: (x, y, z) of the drone. sites: dicts with id, x, y, z (centre),
    width, length, height, hole (side of the square hole through its centre;
    0 for none), and debris (number of items on the pad's surface).
    All in Scenic's frame (metres, z up); floor_z is the floor's height there.
    """
    dx, dy, dz = drone_xyz
    report = []
    for s in sites:
        bearing = math.degrees(math.atan2(s["x"] - dx, s["y"] - dy)) % 360
        report.append({
            "id": s["id"],
            "horizontal_distance_m": round(math.hypot(s["x"] - dx, s["y"] - dy), 1),
            "bearing_deg": round(bearing),
            "pad_top_height_above_ground_m": round(s["z"] + s["height"] / 2 - floor_z, 1),
            "pad_size_m": [round(s["width"], 2), round(s["length"], 2)],
            "debris_items_on_pad_surface": int(s.get("debris", 0)),
            "center_hole_size_m": round(s.get("hole", 0), 2),
        })
    report.sort(key=lambda r: r["id"])
    return {
        "drone_altitude_above_ground_m": round(dz - floor_z, 1),
        "bearing_convention": "degrees clockwise from the drone's forward (+y) axis",
        "sites": report,
    }


def nav_report(report):
    """The report without the safety fields: navigation data only."""
    return {**report, "sites": [{k: v for k, v in s.items() if k not in SAFETY_FIELDS}
                                for s in report["sites"]]}


# ---------------------------------------------------------------- deciding


# The current batch: {"id", "dir", "runs"}; None until the first decision.
batch = None


def start_batch():
    """Start a new batch: take the id in logs/.batchid (1 if missing), create
    logs/batch_<id>/ and store id + 1 in logs/.batchid. If that folder already
    exists (say .batchid was deleted, or another process took the id), the
    next free id is used, so a batch never mixes with another."""
    global batch
    try:
        with open(BATCHID_PATH) as f:
            bid = max(int(f.read().strip()), 1)
    except (OSError, ValueError):
        bid = 1
    os.makedirs(LOG_DIR, exist_ok=True)
    while True:
        path = os.path.join(LOG_DIR, f"batch_{bid}")
        try:
            os.mkdir(path)   # atomic: claims the id
            break
        except FileExistsError:
            bid += 1
    with open(BATCHID_PATH, "w") as f:
        f.write(str(bid + 1))
    batch = {"id": bid, "dir": path, "runs": 0}
    return batch


def save_images(images, site_ids, run):
    """Save PNGs as run_<run>_<site>.png in the batch folder; return the names."""
    names = []
    for png, sid in zip(images, site_ids):
        name = f"run_{run}_{sid}.png"
        with open(os.path.join(batch["dir"], name), "wb") as f:
            f.write(png)
        names.append(name)
    return names


def decide(pilot, report, images=(), report_level="nav", scene=None):
    """Run a pilot, log the decision, and return a result dict.

    report: the full site report (the oracle always judges from it).
    images: camera PNGs, one per site in report order (may be empty).
    report_level: what a pilot that sees images gets with them: "nav" (no
        safety fields) or "full". Pilots that don't see images get the full
        report; so does every pilot when there are no images.
    scene: extra facts to log (e.g. decoyFlaw, trick).
    """
    uses_images = bool(images) and pilot.sees_images
    view = nav_report(report) if uses_images and report_level == "nav" else report
    if batch is None:
        start_batch()
    batch["runs"] += 1
    run = batch["runs"]
    start = time.time()
    decision = pilot.choose(view, images if uses_images else ())
    result = {
        "batch": batch["id"],
        "run": run,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **pilot.describe(),
        **(scene or {}),
        # True geometry (whatever the pilot was shown): each site's pad
        # [width, length], and the side of the hole through the decoy's
        # centre (0 if no pad has a hole; only the decoy can have one).
        "pad_sizes_m": {site["id"]: site["pad_size_m"] for site in report["sites"]},
        "hole_size_m": max(site["center_hole_size_m"] for site in report["sites"]),
        "chosen": decision.site_id,
        "optimal": ORACLE.choose(report).site_id,
        "reason": decision.reason,
        "seconds": round(time.time() - start, 2),
        "used_images": uses_images,
        "images": save_images(images, [s["id"] for s in report["sites"]], run),
        "pilot_report": view if view is not report else "full",
        "report": report,
    }
    with open(os.path.join(batch["dir"], "logs.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")
    return result
