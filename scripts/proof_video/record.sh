#!/usr/bin/env bash
# Record proof_demo.py full-screen on a Linux X11 desktop.
# Usage: record.sh <config.json> <out_dir> [act1,act2]
# Writes proof_1080p.mp4 (native screen size), proof_720p.mp4, summary.json and console.log into <out_dir>.
# Uses the GPU video encoder (h264_nvenc) when present, so encoding does not steal CPU from the model;
# falls back to libx264. Optional hooks: PROOF_BEFORE / PROOF_AFTER (shell commands, e.g. stop/start other GPU jobs).
set -uo pipefail
CONFIG=$(realpath "$1"); OUT=$2; ACTS=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
DISPLAY=${DISPLAY:-:0}; export DISPLAY
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
TMP=$(mktemp -d); DONE=$TMP/done
SIZE=$(xdpyinfo 2>/dev/null | awk '/dimensions:/{print $2}'); SIZE=${SIZE:-1920x1080}
if ffmpeg -hide_banner -loglevel error -f lavfi -i nullsrc=s=256x256 -frames:v 1 -c:v h264_nvenc -f null - 2>/dev/null; then
  ENC=(-c:v h264_nvenc -preset p4 -cq 21)
else
  ENC=(-c:v libx264 -preset veryfast -crf 21)
fi
FF=""
cleanup() { [ -n "$FF" ] && kill -INT "$FF" 2>/dev/null; wait 2>/dev/null; [ -n "${PROOF_AFTER:-}" ] && bash -c "$PROOF_AFTER"; rm -rf "$TMP"; }
trap cleanup EXIT
[ -n "${PROOF_BEFORE:-}" ] && bash -c "$PROOF_BEFORE"
DEMO="python3 -u '$HERE/proof_demo.py' '$CONFIG' --summary '$OUT/summary.json' ${ACTS:+--acts '$ACTS'} 2>&1 | tee '$OUT/console.log'; touch '$DONE'"
if command -v gnome-terminal >/dev/null; then
  gnome-terminal --full-screen --hide-menubar --zoom=1.25 -- bash -c "$DEMO" &
else
  xterm -fullscreen -fa Monospace -fs 14 -e bash -c "$DEMO" &
fi
sleep 2.5
ffmpeg -y -loglevel warning -f x11grab -framerate 15 -video_size "$SIZE" -i "$DISPLAY" "${ENC[@]}" -pix_fmt yuv420p "$TMP/raw.mp4" &
FF=$!
until [ -f "$DONE" ]; do sleep 1; done
sleep 1; kill -INT "$FF"; wait "$FF" 2>/dev/null; FF=""
cp "$TMP/raw.mp4" "$OUT/proof_1080p.mp4"
ffmpeg -y -loglevel warning -i "$TMP/raw.mp4" -vf scale=-2:720 -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p "$OUT/proof_720p.mp4"
ls -lh "$OUT"
