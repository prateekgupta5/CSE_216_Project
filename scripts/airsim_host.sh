# Sourced by the other scripts: set AIRSIM_HOST if it is not already set.
#
# - AirSim answering on 127.0.0.1:41451 (Linux Blocks in WSL): leave AIRSIM_HOST unset.
# - Otherwise, if the Windows host answers on port 41451 (Windows Blocks, reached
#   through WSL's NAT network), set AIRSIM_HOST to the Windows host's address.
_port_open() { timeout 2 bash -c ": </dev/tcp/$1/41451" 2>/dev/null; }

if [[ -z "${AIRSIM_HOST:-}" ]] && ! _port_open 127.0.0.1; then
    _win="$(ip route | awk '/^default/ && !d {print $3; d=1}')"
    if [[ -n "$_win" ]] && _port_open "$_win"; then
        export AIRSIM_HOST="$_win"
        echo "Using AirSim on the Windows host at $AIRSIM_HOST" >&2
    else
        echo "AirSim is not reachable on 127.0.0.1:41451 or ${_win:-the Windows host}:41451." >&2
        echo "Start it first: scripts/start_blocks_windows.sh --fixed-view" >&2
        echo "For Windows Blocks, also allow Blocks.exe through Windows Firewall." >&2
        exit 1
    fi
fi
