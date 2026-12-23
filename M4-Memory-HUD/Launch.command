#!/bin/sh
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then
    python3 -B hud.py && exit 0
elif command -v uv >/dev/null 2>&1; then
    uv run python -B hud.py && exit 0
else
    echo "Install Python 3 and the macOS Command Line Tools."
fi
printf 'Press Return to exit. '
read -r reply
