# Setup

How this project is installed, and how to rebuild it on a fresh machine.
Tested on WSL2 (Ubuntu 26.04) on Windows with an RTX 4070, 2026-12-02/03.

## What runs where

| Part | Where | Notes |
|---|---|---|
| Python 3.11 env with Scenic, AirSim client | WSL, `./.conda` | conda-forge |
| Scenic 3.2.0b1 from PR #488 (AirSim support, unmerged) | `vendor/Scenic` @ `bea964e` | editable install |
| AirSim 1.8.1 Blocks, **Windows** build | `C:\Users\<you>\AirSim\Blocks\WindowsNoEditor\Blocks.exe` | renders with DirectX |
| Connection | WSL → Windows host, port 41451 | host found automatically |

The Linux Blocks build does not work under WSL: without rendering
(`-nullrhi`) it crashes when meshes are exported, Mesa's lavapipe crashes on
the first frame, and the package ships only Vulkan shaders.

## Fresh install

1. **Python env** (system Python is too new; Anaconda's default channels need a ToS):
   ```bash
   ~/miniconda3/bin/conda create -y -p ./.conda --override-channels -c conda-forge python=3.11 pip
   ```
2. **Scenic from PR #488:**
   ```bash
   git clone https://github.com/lucyhorowitz/Scenic.git vendor/Scenic
   git -C vendor/Scenic checkout bea964e4bd9be6a65794df6f1a88a6d387592f58
   ./.conda/bin/pip install -e "vendor/Scenic[test]"
   ```
3. **AirSim client and pinned dependencies** (order matters; see `requirements-airsim.txt`):
   ```bash
   ./.conda/bin/pip install -r requirements-airsim.txt
   ./.conda/bin/pip install --no-build-isolation airsim==1.8.1
   ./.conda/bin/pip install --no-deps --force-reinstall opencv-python==4.10.0.84 opencv-contrib-python==4.10.0.84
   ./.conda/bin/pip check            # expect: No broken requirements found.
   ```
   The last line is needed because Scenic pulls in `opencv-python` 4.14, which
   requires NumPy 2, while AirSim needs NumPy 1.26.
4. **Ollama** for the AI pilot (no Python package needed; it uses Ollama's HTTP API):
   install Ollama, then `ollama pull <model>` for each model you want to test.
5. **Windows Blocks:**
   ```bash
   mkdir -p /mnt/c/Users/<you>/AirSim && cd /mnt/c/Users/<you>/AirSim
   curl -sSL -o Blocks.zip https://github.com/microsoft/AirSim/releases/download/v1.8.1-windows/Blocks.zip
   unzip -q Blocks.zip && rm Blocks.zip
   ```
   On first launch, allow Blocks.exe through Windows Firewall **on Public
   networks** (WSL's virtual network counts as public).
6. **AI pilot config**: `config/ai_pilot.json` names the model and the Ollama host.

## World info

Scenic needs world info for the map: the meshes of the objects it can spawn.
`worldinfo/blocks-empty/` holds an empty object list (`worldInfo.json` is `[]`,
so Scenic loads none of the map) and the asset meshes (`assets/`: `Cube`,
`Sphere`, `Cone`, `Quadrotor1`, ...).

The assets were exported from a running Windows Blocks with PR #488's
`generateWorldInfo.py`. That generator ignores `AIRSIM_HOST`, so it was run
through a wrapper that points `airsim.MultirotorClient` at the Windows host.
The wrapper and the full-map world info are archived in
`/home/prateek/cse216Project_removed/` (`scripts/generate_worldinfo*`,
`worldinfo/blocks/`); restore them only to regenerate.

## Helper scripts

- `scripts/start_blocks_windows.sh [--fixed-view] [--pr-settings]`: starts
  Windows Blocks from WSL in a 1280×720 window. It copies the settings file next
  to Blocks.exe first.
  - default settings: `config/one_drone_settings.json` (the PR's settings with only `Drone0` created)
  - `--fixed-view`: AirSim's Manual view mode, so the camera stays where the scenario puts it
  - `--pr-settings`: the PR's own settings (also creates an idle `Drone1`)
- `scripts/airsim_host.sh`: sourced by other shells to set `AIRSIM_HOST`.
  `evaluate_llm_landing.py` does the same detection itself, so it is optional.

## Known issues in PR #488

The PR's code is unchanged; the scenario works around these.

- **`centerOffset` is 100× too large.** For `Quadrotor1` it puts the drone's
  Scenic z 3.32 m below its true height. The scenario adds the correction
  (`zCorrection`) when it reads the drone's position.
- **`FlyToPosition(pidMode=True)`** (the default) ignores `centerOffset`, so the
  drone stops about 2.8 m below its goal. The scenario uses its own `FlyTo`
  velocity controller.
- **`on ground` doesn't work**: the ground object is mispositioned by the same
  offset. The floor height is a parameter (`floorZ = -0.52`): the floor is
  1.02 m below AirSim's origin, and `worldOffset` (50 Unreal units) adds 0.5 m.
- **`generateWorldInfo.py` ignores `AIRSIM_HOST`** (see World info).
- Restart Blocks before long runs; a long-running instance can misbehave. If it
  hangs, close every Blocks.exe (`taskkill /IM Blocks.exe /F` in PowerShell);
  a leftover instance keeps port 41451.

## Installed versions

| Package | Version |
|---|---|
| Python | 3.11.18 (conda-forge) |
| scenic | 3.2.0b1, editable from `vendor/Scenic` @ `bea964e` |
| airsim | 1.8.1 |
| msgpack-rpc-python | 0.4.1 |
| numpy | 1.26.4 |
| opencv-python / opencv-contrib-python | 4.10.0.84 |
| Ollama (snap) | 0.40.2 |
| AirSim Blocks (Windows) | 1.8.1 |
