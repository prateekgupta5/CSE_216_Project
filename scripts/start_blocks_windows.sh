#!/usr/bin/env bash
# Start the WINDOWS build of AirSim 1.8.1 Blocks from WSL. It renders with DirectX
# on the real GPU, which Linux Blocks cannot do under WSL.
#
# Installed at C:\Users\<you>\AirSim\Blocks\WindowsNoEditor\Blocks.exe.
#
# Settings: by default config/one_drone_settings.json, the PR's settings with only
# Drone0 created at startup (the PR's simulator adds more drones when a scene needs
# them). --pr-settings uses the PR's own file, which also creates an idle Drone1.
# The chosen file is copied next to Blocks.exe so Blocks gets a plain Windows path.
#
# --fixed-view starts Blocks in AirSim's Manual view mode: the window's camera stays
# where a scenario puts it (llmLanding.scenic aims it over both landing pads) instead
# of chasing the drone. Arrow keys / Page Up / Page Down still move it by hand.
#
# Usage: scripts/start_blocks_windows.sh [--pr-settings] [--fixed-view] [extra Unreal args]
# First launch: Windows Firewall asks about Blocks.exe. Allow it on Public networks:
# WSL reaches Windows over a virtual network that Windows treats as public.
set -euo pipefail
WINHOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
AIRSIM_DIR="$WINHOME/AirSim"
EXE="$AIRSIM_DIR/Blocks/WindowsNoEditor/Blocks.exe"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

SRC="$ROOT/config/one_drone_settings.json"
VIEW=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pr-settings) SRC="$ROOT/vendor/Scenic/examples/airsim/settings/simple_drone_settings.json"; shift ;;
        --fixed-view)  VIEW="Manual"; shift ;;
        *) break ;;
    esac
done

NAME="$(basename "$SRC" .json)${VIEW:+_fixed_view}.json"
if [[ -n "$VIEW" ]]; then
    python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); s["ViewMode"]=sys.argv[2]; json.dump(s, open(sys.argv[3], "w"), indent=2)' \
        "$SRC" "$VIEW" "$AIRSIM_DIR/$NAME"
else
    cp "$SRC" "$AIRSIM_DIR/$NAME"
fi
SETTINGS="$(wslpath -w "$AIRSIM_DIR/$NAME")"

if [[ ! -f "$EXE" ]]; then
    echo "Windows Blocks not found at $EXE" >&2
    exit 1
fi
echo "Settings: $SETTINGS"
echo "Windows host address (AIRSIM_HOST): $(ip route | awk '/^default/ && !d {print $3; d=1}')"
exec "$EXE" -settings="$SETTINGS" -windowed -ResX=1280 -ResY=720 "$@"
