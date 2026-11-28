#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MESH_DIR="${ROOT_DIR}/assets/meshes"
HDRI_DIR="${ROOT_DIR}/assets/hdri"

mkdir -p "${MESH_DIR}" "${HDRI_DIR}"

fetch() {
  local url="$1"
  local dst="$2"
  if [[ -f "${dst}" && -s "${dst}" ]]; then
    echo "[skip] $(basename "${dst}") already exists"
    return
  fi
  echo "[fetch] $(basename "${dst}")"
  curl -fL --retry 3 --connect-timeout 15 -o "${dst}" "${url}"
}

# Standard graphics meshes
fetch "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj" \
      "${MESH_DIR}/stanford-bunny.obj"
fetch "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/spot.obj" \
      "${MESH_DIR}/spot.obj"
fetch "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/armadillo.obj" \
      "${MESH_DIR}/armadillo.obj"

# CC0 Poly Haven HDRIs
fetch "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/studio_small_09_2k.hdr" \
      "${HDRI_DIR}/studio_small_09_2k.hdr"
fetch "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/kloofendal_48d_partly_cloudy_puresky_2k.hdr" \
      "${HDRI_DIR}/puresky_2k.hdr"

echo "All assets ready under ${ROOT_DIR}/assets/"
