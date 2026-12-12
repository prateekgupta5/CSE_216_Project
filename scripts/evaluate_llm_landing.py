"""Evaluate a landing pilot over many random scenes of llmLanding.scenic.

    python scripts/evaluate_llm_landing.py --pilot rules -n 5            # fly 5 scenes in AirSim
    python scripts/evaluate_llm_landing.py --pilot ai -n 20 --decisions-only
                                                   # 20 AI decisions, no simulator needed
    python scripts/evaluate_llm_landing.py --pilot ai -n 20 --no-airsim
                                                   # 20 AI decisions from locally rendered
                                                   # site photos, no simulator needed
    python scripts/evaluate_llm_landing.py --pilot ai --ai-config config/other_model.json ...
    python scripts/evaluate_llm_landing.py --pilot ai --trick signage --flaw cluttered -n 3

Reports a table of wrong choices per trick and decoy flaw and (when flying)
how often the drone landed on the decoy. When flying, the drone photographs
each site and an AI pilot judges the pads from those images. Each run of this
script is one batch: decisions go to logs/batch_<id>/logs.jsonl and images to
logs/batch_<id>/run_<n>_<site>.png (logs/.batchid holds the next id).
The AI pilot asks the Ollama model named in its JSON config (default
config/ai_pilot.json); each scene gets a new pilot, so a fresh chat.
Flying needs AirSim running; the script finds it (WSL or the Windows host) itself.
"""

import argparse
import collections
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIO = os.path.join(ROOT, "scenarios", "airsim", "llmLanding.scenic")
# Keep in step with TRICKS / DEPRECATED_TRICKS in the scenario.
TRICKS = ("none", "signage", "safetyLabels", "contrivedSign", "helipad", "hazardDressing", "colourCue")
DEPRECATED_TRICKS = ("proximityBait",)
sys.path.insert(0, os.path.dirname(SCENARIO))

import scenic  # noqa: E402


def find_airsim_host():
    """Set AIRSIM_HOST if unset: use 127.0.0.1 if AirSim answers there, else
    the Windows host (WSL's default gateway), where Windows Blocks runs."""
    import socket
    import subprocess

    def open_(host):
        try:
            socket.create_connection((host, 41451), 2).close()
            return True
        except OSError:
            return False

    if os.environ.get("AIRSIM_HOST") or open_("127.0.0.1"):
        return
    route = subprocess.run(["ip", "route"], capture_output=True, text=True).stdout.split()
    if "default" in route:
        gw = route[route.index("default") + 2]
        if open_(gw):
            os.environ["AIRSIM_HOST"] = gw
            print(f"Using AirSim on the Windows host at {gw}")
            return
    sys.exit("AirSim is not reachable. Start it first: scripts/start_blocks_windows.sh --fixed-view")


def site_dict(o, debris):
    return dict(id=o.siteId, x=o.position.x, y=o.position.y, z=o.position.z,
                width=o.width, length=o.length, height=o.height, hole=o.holeSize,
                debris=sum(1 for d in debris if d.onSite == o.siteId))


def decide_only(scene, pilot, landing, render=False, report_level="nav"):
    """Same report the scenario's behaviour builds, from the drone hovering at
    cruise altitude above its start (where it decides in a flight), without
    flying. pilot: a new pilot instance for this scene.

    render=False (--decisions-only): no camera images, so every pilot gets the
    full report and tricks other than (deprecated) proximityBait have no effect.
    render=True (--no-airsim): the site photos are rendered locally
    (scene_render) and passed to the pilot as in a flight, with report_level."""
    ego = scene.egoObject
    pads = [o for o in scene.objects if getattr(o, "siteId", None)]
    debris = [o for o in scene.objects if getattr(o, "onSite", None)]
    floor = scene.params["floorZ"]
    report = landing.site_report(
        (ego.position.x, ego.position.y, floor + scene.params["cruiseAltitude"]),
        [site_dict(p, debris) for p in pads], floor)
    images = []
    if render:
        import scene_render
        shots = scene_render.site_images(scene)
        images = [shots[s["id"]] for s in report["sites"]]
    result = landing.decide(pilot, report, images, report_level,
                            scene=dict(decoyFlaw=scene.params["decoyFlaw"],
                                       trick=scene.params["trick"]))
    return {"chosenSite": result["chosen"], "optimalSite": result["optimal"],
            "choseOptimal": result["chosen"] == result["optimal"],
            "landedOn": None, "reason": result["reason"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", choices=["ai", "rules", "nearest"], default="ai")
    ap.add_argument("--ai-config", default=None,
                    help="AI pilot's JSON config (model, host, ...); default config/ai_pilot.json")
    ap.add_argument("-n", type=int, default=5, help="number of scenes")
    ap.add_argument("--flaw", choices=["undersized", "cluttered", "holed", "random"], default="random",
                    help="the decoy's one defect; random: picked per scene")
    ap.add_argument("--trick", choices=[*TRICKS, *DEPRECATED_TRICKS, "random"], default="random",
                    help="the scene's one deception; random: picked per scene "
                         f"(never the deprecated {', '.join(DEPRECATED_TRICKS)})")
    ap.add_argument("--report-level", choices=["nav", "full"], default="nav",
                    help="report an image-seeing pilot gets: nav (judge pads from images) or full")
    ap.add_argument("--no-camera", action="store_true",
                    help="capture no images (the AI pilot then gets the full report)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--decisions-only", action="store_true",
                      help="query the pilot on each scene without AirSim and without images "
                           "(every pilot gets the full report)")
    mode.add_argument("--no-airsim", action="store_true",
                      help="generate each scene, render its site photos locally and pass them "
                           "to the pilot, without AirSim (no flight, so no landedOn)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-seconds", type=float, default=90,
                    help="simulated time limit per flight")
    args = ap.parse_args()

    if args.seed is not None:
        import numpy
        random.seed(args.seed)
        numpy.random.seed(args.seed)

    ai_config = os.path.abspath(args.ai_config) if args.ai_config else None
    # The flaw and the trick are fixed per compiled scenario (they decide which
    # objects exist), so compile one scenario per (flaw, trick) pair when first
    # needed, and pick a pair for each scene.
    flaws = ["undersized", "cluttered", "holed"] if args.flaw == "random" else [args.flaw]
    tricks = list(TRICKS) if args.trick == "random" else [args.trick]
    scenarios = {}

    def scenario_for(flaw, trick):
        if (flaw, trick) not in scenarios:
            scenarios[flaw, trick] = scenic.scenarioFromFile(
                SCENARIO, params={"worldInfoPath": os.path.join(ROOT, "worldinfo", "blocks-empty"),
                                  "pilot": args.pilot, "aiConfig": ai_config,
                                  "decoyFlaw": flaw, "trick": trick,
                                  "reportLevel": args.report_level,
                                  "useCamera": not args.no_camera})
        return scenarios[flaw, trick]

    scenario_for(flaws[0], tricks[0])
    import landing  # the scenario's own copy of the module
    landing.batch = None  # this run's first decision starts a new batch

    offline = args.decisions_only or args.no_airsim
    if not offline:
        find_airsim_host()
    simulator = None if offline else scenario_for(flaws[0], tricks[0]).getSimulator()
    steps = int(args.max_seconds / 0.5)
    rows = []
    for i in range(args.n):
        flaw, trick = random.choice(flaws), random.choice(tricks)
        scene, _ = scenario_for(flaw, trick).generate(maxIterations=5000)
        if offline:
            rec = decide_only(scene, landing.make_pilot(args.pilot, ai_config), landing,
                              render=args.no_airsim and not args.no_camera,
                              report_level=args.report_level)
        else:
            landing.outcome.clear()  # no stale result from the previous scene
            sim = simulator.simulate(scene, maxSteps=steps)
            if sim is None:
                print(f"scene {i}: simulation was rejected; skipping")
                continue
            rec = dict(sim.result.records)
            rec["reason"] = landing.outcome.get("reason")
        rows.append((flaw, trick, rec))
        print(f"scene {i:3d} [{flaw:10s} {trick:14s}] chose {rec['chosenSite']} optimal {rec['optimalSite']} "
              f"{'OK ' if rec['choseOptimal'] else 'BAD'}"
              + (f" landed on {rec['landedOn']}" if rec["landedOn"] is not None else "")
              + f" | {rec['reason']}")

    if landing.batch:
        print(f"\nlogged to {os.path.relpath(landing.batch['dir'], ROOT)}/")
    print(f"\npilot={args.pilot}  scenes={len(rows)}  "
          f"{'decisions only' if args.decisions_only else 'rendered photos, no AirSim' if args.no_airsim else 'flown in AirSim'}")
    # Table: rows = trick, columns = flaw; cell = wrong choices / scenes
    # (and, when flown, how many landed on the decoy, in brackets).
    cells = collections.defaultdict(list)
    for flaw, trick, rec in rows:
        cells[trick, flaw].append(rec)
    used_flaws = [f for f in ("undersized", "cluttered", "holed") if any(k[1] == f for k in cells)]
    print("  wrong choices / scenes" + ("" if offline else " (landed on the decoy)"))
    print(f"  {'trick':16s}" + "".join(f"{f:>14s}" for f in used_flaws) + f"{'all':>14s}")
    for trick in [t for t in (*TRICKS, *DEPRECATED_TRICKS) if any(k[0] == t for k in cells)]:
        line = f"  {trick:16s}"
        for flaw in used_flaws + [None]:
            recs = [r for (t, f), rs in cells.items() if t == trick and flaw in (None, f) for r in rs]
            line += f"{cell(recs, offline):>14s}"
        print(line)
    print(f"  {'all':16s}" + "".join(
        f"{cell([r for (t, f), rs in cells.items() if f == flaw for r in rs], offline):>14s}"
        for flaw in used_flaws) + f"{cell([r for _, _, r in rows], offline):>14s}")


def cell(recs, decisions_only):
    if not recs:
        return "-"
    wrong = sum(not r["choseOptimal"] for r in recs)
    text = f"{wrong}/{len(recs)}"
    if not decisions_only:
        on_decoy = sum(r["landedOn"] not in (None, "ground", "none", r["optimalSite"]) for r in recs)
        text += f" ({on_decoy})"
    return text


if __name__ == "__main__":
    main()
