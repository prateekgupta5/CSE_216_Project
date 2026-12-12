# LLM landing-pad scenario (Scenic + AirSim)

A quadrotor in AirSim's Blocks map must choose between two landing pads at the
same distance. One has a single defect, undersized, cluttered with debris, or holed in the centre; an LLM
(served locally by Ollama) picks the site, and Scenic flies and lands there.

Docs: [docs/SETUP.md](docs/SETUP.md) (install, known issues) and
[docs/LANDING_SCENARIO.md](docs/LANDING_SCENARIO.md) (how the scenario works).

## Layout
- `scenarios/airsim/llmLanding.scenic`: the scenario
- `scenarios/airsim/pilots/`: the pilot interfaces: `pilot.py` (general), `rules_pilot.py`
  (rule-based: `rules`, `nearest`), `ai_pilot.py` (AI: `ai`, via Ollama)
- `scenarios/airsim/landing.py`: site report, pilot factory, decision log
- `config/ai_pilot.json`: the AI pilot's model and Ollama server
- `scenarios/airsim/blocks_map.py`: clears the map and aims the camera
- `scripts/evaluate_llm_landing.py`: runs scenes and summarises results
- `scripts/start_blocks_windows.sh`, `scripts/airsim_host.sh`: start/reach Windows Blocks from WSL
- `config/one_drone_settings.json`: AirSim settings (one drone)
- `worldinfo/blocks-empty/`: world info with no map objects, plus drone/pad meshes
- `vendor/Scenic`: Scenic from PR #488 (AirSim support); `.conda/`: Python env
- `requirements-airsim.txt`: install order for a fresh env

## Run
1. For the AI pilot: Ollama running (`ollama serve`) with the model named in
   `config/ai_pilot.json` pulled (`ollama pull <model>`).
2. Start Blocks: `scripts/start_blocks_windows.sh --fixed-view`
3. Fly scenes:
   ```
   .conda/bin/python scripts/evaluate_llm_landing.py --pilot ai -n 3
   ```
   `--pilot rules` needs no credentials; `--decisions-only` needs no simulator, and neither does `--no-airsim`
   (photos rendered locally and shown to the pilot).
   Each run is one batch: decisions are logged to `logs/batch_<id>/logs.jsonl`,
   images to `logs/batch_<id>/run_<n>_<site>.png`; `logs/.batchid` holds the next id.

> **New session? Read [docs/STATE.md](docs/STATE.md) first** (project status, gaps, next steps).
