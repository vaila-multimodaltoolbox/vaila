#!/usr/bin/env bash
# ============================================================================
# setup_sam4dcap.sh — OpenSim digital-twin resources for vaila/sam4dcap_twin.py
# ============================================================================
# Update Date: 09 December 2026
# Version: 0.4.19
#
# What it does (nothing here needs a GPU, conda or the SMPL model):
#   1. Installs the official OpenSim 4.6 Python wheel (PyPI, Apache-2.0) into
#      the current uv environment as a DELTA install (never `uv sync`, so the
#      CUDA torch wheels stay untouched).
#   2. Sparse-clones, into .local/third_party/ (git-ignored):
#        - opencap-org/opencap-core   (Apache-2.0): LaiUhlrich2022 model,
#          marker sets, Scale and IK setup XMLs (opensimPipeline/).
#        - facebookresearch/MHR       (Apache-2.0): mhr2smpl_mapping.npz, the
#          barycentric MHR -> SMPL surface mapping (+ LICENSE).
#        - wanglihx/SAM4Dcap-core     (no licence published): ONLY the two
#          marker-index YAMLs + README. Read at run time, never copied into
#          vailá. The SMPL .pkl files and the ~690 MB of videos are NOT fetched.
#        - opensim-org/opensim-models (no licence file): ONLY Geometry/ (bone
#          .vtp meshes, ~15 MB) for the Blender / mkvis3d scene and for opening
#          the scaled .osim with bones. Downloaded at run time, never vendored.
#
# Exit codes: 0 ready | 2 a required file is missing | 3 `import opensim` fails
# ============================================================================
set -euo pipefail

# A bare `uv run` re-resolves the project with the default dependency groups
# (dev + cpu), which on a CUDA machine silently replaces the CUDA wheels with
# the CPU ones. Use the environment exactly as the installer left it.
export UV_NO_SYNC="${UV_NO_SYNC:-1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
TP_DIR="${REPO_ROOT}/.local/third_party"
OPENCAP_DIR="${TP_DIR}/opencap-core"
MHR_DIR="${TP_DIR}/MHR"
SAM4DCAP_DIR="${TP_DIR}/SAM4Dcap-core"
MODELS_DIR="${TP_DIR}/opensim-models"

mkdir -p "${TP_DIR}"

echo ">> vailá — SAM4Dcap Twin (OpenSim) setup"
echo "   repo root: ${REPO_ROOT}"

# sparse_clone <url> <dest> <cone|no-cone> <paths...>
sparse_clone() {
  local url="$1" dest="$2" mode="$3"
  shift 3
  if [[ ! -d "${dest}/.git" ]]; then
    echo "   cloning ${url} -> ${dest}"
    git clone --depth 1 --filter=blob:none --sparse "${url}" "${dest}"
  else
    echo "   updating ${dest}"
    git -C "${dest}" pull --ff-only || echo "   (warning) git pull failed; keeping existing checkout"
  fi
  if [[ "${mode}" == "no-cone" ]]; then
    git -C "${dest}" sparse-checkout set --no-cone "$@"
  else
    git -C "${dest}" sparse-checkout set "$@"
  fi
  echo "   commit: $(git -C "${dest}" rev-parse HEAD)"
}

echo ">> [1/5] Installing OpenSim 4.6 (PyPI wheel) into the uv environment..."
(cd "${REPO_ROOT}" && uv pip install --no-config "opensim>=4.6")

echo ">> [2/5] opencap-core (model + marker sets + Scale/IK setups)..."
sparse_clone https://github.com/opencap-org/opencap-core.git "${OPENCAP_DIR}" cone \
  opensimPipeline/Models opensimPipeline/Scaling opensimPipeline/IK

echo ">> [3/5] MHR surface mapping + SAM4Dcap marker YAMLs..."
sparse_clone https://github.com/facebookresearch/MHR.git "${MHR_DIR}" no-cone \
  /LICENSE /tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz
sparse_clone https://github.com/wanglihx/SAM4Dcap-core.git "${SAM4DCAP_DIR}" no-cone \
  /README.md \
  /SAM4Dcap/align_43marks/markers_lai_43.yaml \
  /SAM4Dcap/align_43marks/updated_mapping.csv \
  /SAM4Dcap/select/data/bsm_markers.yaml

echo ">> [4/5] opensim-models bone geometry (.vtp) for the 3D scene..."
sparse_clone https://github.com/opensim-org/opensim-models.git "${MODELS_DIR}" no-cone \
  /Geometry/

echo ">> [5/5] Validating layout..."
missing=0
for f in \
  "${OPENCAP_DIR}/opensimPipeline/Models/LaiUhlrich2022.osim" \
  "${OPENCAP_DIR}/opensimPipeline/Models/LaiUhlrich2022_markers_augmenter.xml" \
  "${OPENCAP_DIR}/opensimPipeline/Models/LaiUhlrich2022_markers_openpose.xml" \
  "${OPENCAP_DIR}/opensimPipeline/Scaling/Setup_scaling_LaiUhlrich2022.xml" \
  "${OPENCAP_DIR}/opensimPipeline/Scaling/Setup_scaling_LaiUhlrich2022_any_pose.xml" \
  "${OPENCAP_DIR}/opensimPipeline/Scaling/Setup_scaling_LaiUhlrich2022_openpose.xml" \
  "${OPENCAP_DIR}/opensimPipeline/IK/Setup_IK.xml" \
  "${OPENCAP_DIR}/opensimPipeline/IK/Setup_IK_openpose.xml" \
  "${MHR_DIR}/tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz" \
  "${SAM4DCAP_DIR}/SAM4Dcap/align_43marks/markers_lai_43.yaml" \
  "${SAM4DCAP_DIR}/SAM4Dcap/select/data/bsm_markers.yaml"; do
  if [[ -f "${f}" ]]; then
    echo "   OK:      ${f}"
  else
    echo "   MISSING: ${f}"
    missing=1
  fi
done
if [[ "${missing}" -ne 0 ]]; then
  echo ">> Some files are missing (network or sparse-checkout problem). Re-run this script."
  exit 2
fi

(cd "${REPO_ROOT}" && uv run --no-sync python -c "
import hashlib, numpy as np, opensim
m = np.load('${MHR_DIR}/tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz')
assert m['triangle_ids'].shape == (6890,), m['triangle_ids'].shape
assert m['baryc_coords'].shape == (6890, 3), m['baryc_coords'].shape
sha = hashlib.sha256(open('${MHR_DIR}/tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz', 'rb').read()).hexdigest()
print('   OK:      opensim', opensim.GetVersion())
print('   OK:      mhr2smpl_mapping.npz (6890 SMPL vertices) sha256', sha[:16])
") || {
  echo "   ERROR:   'import opensim' or the mapping check failed."
  echo "            Try: uv pip install --no-config 'opensim>=4.6'"
  exit 3
}

# Every bone mesh the LaiUhlrich2022 model references must be in Geometry/.
geo_missing=0
while read -r vtp; do
  [[ -z "${vtp}" ]] && continue
  if [[ ! -f "${MODELS_DIR}/Geometry/${vtp}" ]]; then
    echo "   MISSING: ${MODELS_DIR}/Geometry/${vtp}"
    geo_missing=1
  fi
done < <(grep -o '<mesh_file>[^<]*</mesh_file>' \
  "${OPENCAP_DIR}/opensimPipeline/Models/LaiUhlrich2022.osim" | sed 's/<[^>]*>//g' | sort -u)
if [[ "${geo_missing}" -ne 0 ]]; then
  echo ">> Bone geometry incomplete. Re-run this script."
  exit 2
fi
echo "   OK:      bone geometry ($(grep -o '<mesh_file>[^<]*</mesh_file>' \
  "${OPENCAP_DIR}/opensimPipeline/Models/LaiUhlrich2022.osim" | sort -u | wc -l) .vtp) in ${MODELS_DIR}/Geometry"

echo ""
echo ">> Done. SAM4Dcap Twin is ready."
echo "   GUI: vaila.py -> Markerless 3D -> SAM4Dcap Twin -> OpenSim"
echo "   CLI: uv run --no-sync python -u vaila/sam4dcap_twin.py -i <sam3dinov3 or mono_dlt folder> \\"
echo "          --marker-set opencap43 --mass-kg 70 --height-m 1.75"
echo "   3D:  uv run --no-sync python -u vaila/sam4dcap_scene.py -i <processed_sam4dcap_*> --open blender|mkvis3d"
exit 0
