#!/usr/bin/env bash
# Parallel 4xA100 headless Blender 4.2 Cycles rendering + high-bitrate MP4 compilation.
#
# Usage:
#   bash render/launch_4gpu.sh outputs/midterm_jelly_water ~/tools/blender-4.2.23-linux-x64/blender 128 [NUM_GPUS]
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <sim_dir> <blender_bin> [samples=128] [num_gpus=4]"
  exit 1
fi

SIM_DIR="$1"
BLENDER_BIN="$2"
SAMPLES="${3:-128}"
NUM_GPUS="${4:-4}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MANIFEST="${SIM_DIR}/manifest.json"
if [[ ! -f "${MANIFEST}" ]]; then
  echo "Error: manifest.json not found in ${SIM_DIR}"
  exit 1
fi

NUM_FRAMES=$(python3 -c "import json; print(json.load(open('${MANIFEST}'))['num_frames'])")
FPS=$(python3 -c "import json; print(json.load(open('${MANIFEST}'))['fps'])")

echo "[4GPU-Render] Sim: ${SIM_DIR} | Frames: ${NUM_FRAMES} @ ${FPS} fps | Samples: ${SAMPLES} | GPUs: ${NUM_GPUS}"

CHUNK=$(( (NUM_FRAMES + NUM_GPUS - 1) / NUM_GPUS ))
PIDS=()

for (( gpu=0; gpu<NUM_GPUS; gpu++ )); do
  START=$(( gpu * CHUNK ))
  END=$(( START + CHUNK ))
  if (( END > NUM_FRAMES )); then END=${NUM_FRAMES}; fi
  if (( START >= END )); then continue; fi

  echo "  -> Launching GPU ${gpu}: frames [${START}, ${END})"
  SKIP_FLAG="--skip-existing"
  if [[ "${FORCE_OVERWRITE:-0}" == "1" ]]; then
    SKIP_FLAG=""
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" "${BLENDER_BIN}" --background \
    --python "${ROOT_DIR}/render/render_frame.py" -- \
    --sim-dir "${SIM_DIR}" --start "${START}" --end "${END}" \
    --samples "${SAMPLES}" --device CUDA ${SKIP_FLAG} \
    > "${SIM_DIR}/render_gpu${gpu}.log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done

if [[ "${FAIL}" -ne 0 ]]; then
  echo "[4GPU-Render] One or more GPU workers failed. Check ${SIM_DIR}/render_gpu*.log"
  exit 1
fi

# Compile PNG sequence to high-quality H.264 MP4 (avoid `uv run` so pinned server wheels stay untouched)
PY_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  PY_BIN="python3"
fi
FFMPEG_BIN=$(command -v ffmpeg || "${PY_BIN}" -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
OUT_MP4="${SIM_DIR}/final_${SAMPLES}spp.mp4"

"${FFMPEG_BIN}" -y -framerate "${FPS}" \
  -i "${SIM_DIR}/renders/frame_%04d.png" \
  -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart \
  "${OUT_MP4}"

echo "[4GPU-Render] Done! Cinema MP4 saved to ${OUT_MP4}"
