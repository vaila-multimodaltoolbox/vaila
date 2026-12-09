# ============================================================================
# setup_sam4dcap.ps1 — OpenSim digital-twin resources for vaila/sam4dcap_twin.py
# (Windows PowerShell twin of bin/setup_sam4dcap.sh)
# ============================================================================
# Update Date: 09 December 2026
# Version: 0.4.19
#
# NOT YET RUN UNDER pwsh by the maintainers -- the bash twin is the verified one.
#
#   1. Installs the official OpenSim 4.6 wheel (PyPI, Apache-2.0) into the uv
#      environment as a DELTA install (never `uv sync`: keeps the CUDA wheels).
#   2. Sparse-clones into .local\third_party\ (git-ignored):
#        opencap-org/opencap-core  (Apache-2.0)  model + marker sets + setups
#        facebookresearch/MHR      (Apache-2.0)  mhr2smpl_mapping.npz + LICENSE
#        wanglihx/SAM4Dcap-core    (no licence)  ONLY the two marker YAMLs + README
#          (never the SMPL .pkl files or the ~690 MB of videos)
#        opensim-org/opensim-models (no licence file) ONLY /Geometry/ (bone .vtp,
#          ~15 MB) for the Blender / mkvis3d scene (vaila/sam4dcap_scene.py)
#
# Exit codes: 0 ready | 2 a required file is missing | 3 `import opensim` fails
# ============================================================================
$ErrorActionPreference = "Stop"

# A bare `uv run` re-resolves the project with the default dependency groups
# (dev + cpu), which on a CUDA machine silently replaces the CUDA wheels with
# the CPU ones. Use the environment exactly as the installer left it.
If (-not $env:UV_NO_SYNC) { $env:UV_NO_SYNC = "1" }

$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot    = Resolve-Path (Join-Path $ScriptDir "..")
$TpDir       = Join-Path $RepoRoot ".local\third_party"
$OpenCapDir  = Join-Path $TpDir "opencap-core"
$MhrDir      = Join-Path $TpDir "MHR"
$Sam4dcapDir = Join-Path $TpDir "SAM4Dcap-core"
$ModelsDir   = Join-Path $TpDir "opensim-models"

New-Item -ItemType Directory -Path $TpDir -Force | Out-Null

Write-Host ">> vaila - SAM4Dcap Twin (OpenSim) setup"
Write-Host "   repo root: $RepoRoot"

function Invoke-SparseClone {
  param([string]$Url, [string]$Dest, [switch]$NoCone, [string[]]$Paths)
  if (-not (Test-Path (Join-Path $Dest ".git"))) {
    Write-Host "   cloning $Url -> $Dest"
    git clone --depth 1 --filter=blob:none --sparse $Url $Dest
  } else {
    Write-Host "   updating $Dest"
    try { git -C $Dest pull --ff-only | Out-Null } catch { Write-Warning "git pull failed; keeping existing checkout" }
  }
  if ($NoCone) {
    git -C $Dest sparse-checkout set --no-cone @Paths
  } else {
    git -C $Dest sparse-checkout set @Paths
  }
  Write-Host "   commit: $(git -C $Dest rev-parse HEAD)"
}

Write-Host ">> [1/5] Installing OpenSim 4.6 (PyPI wheel) into the uv environment..."
Push-Location $RepoRoot
try { uv pip install --no-config "opensim>=4.6" } finally { Pop-Location }

Write-Host ">> [2/5] opencap-core (model + marker sets + Scale/IK setups)..."
Invoke-SparseClone -Url "https://github.com/opencap-org/opencap-core.git" -Dest $OpenCapDir `
  -Paths @("opensimPipeline/Models", "opensimPipeline/Scaling", "opensimPipeline/IK")

Write-Host ">> [3/5] MHR surface mapping + SAM4Dcap marker YAMLs..."
Invoke-SparseClone -Url "https://github.com/facebookresearch/MHR.git" -Dest $MhrDir -NoCone `
  -Paths @("/LICENSE", "/tools/mhr_smpl_conversion/assets/mhr2smpl_mapping.npz")
Invoke-SparseClone -Url "https://github.com/wanglihx/SAM4Dcap-core.git" -Dest $Sam4dcapDir -NoCone `
  -Paths @("/README.md", "/SAM4Dcap/align_43marks/markers_lai_43.yaml",
           "/SAM4Dcap/align_43marks/updated_mapping.csv", "/SAM4Dcap/select/data/bsm_markers.yaml")

Write-Host ">> [4/5] Bone geometry (opensim-models /Geometry/) for the 3D scene..."
Invoke-SparseClone -Url "https://github.com/opensim-org/opensim-models.git" -Dest $ModelsDir -NoCone `
  -Paths @("/Geometry/")

Write-Host ">> [5/5] Validating layout..."
$Mapping = Join-Path $MhrDir "tools\mhr_smpl_conversion\assets\mhr2smpl_mapping.npz"
$missing = 0
@(
  (Join-Path $OpenCapDir "opensimPipeline\Models\LaiUhlrich2022.osim"),
  (Join-Path $OpenCapDir "opensimPipeline\Models\LaiUhlrich2022_markers_augmenter.xml"),
  (Join-Path $OpenCapDir "opensimPipeline\Models\LaiUhlrich2022_markers_openpose.xml"),
  (Join-Path $OpenCapDir "opensimPipeline\Scaling\Setup_scaling_LaiUhlrich2022.xml"),
  (Join-Path $OpenCapDir "opensimPipeline\Scaling\Setup_scaling_LaiUhlrich2022_any_pose.xml"),
  (Join-Path $OpenCapDir "opensimPipeline\Scaling\Setup_scaling_LaiUhlrich2022_openpose.xml"),
  (Join-Path $OpenCapDir "opensimPipeline\IK\Setup_IK.xml"),
  (Join-Path $OpenCapDir "opensimPipeline\IK\Setup_IK_openpose.xml"),
  $Mapping,
  (Join-Path $Sam4dcapDir "SAM4Dcap\align_43marks\markers_lai_43.yaml"),
  (Join-Path $Sam4dcapDir "SAM4Dcap\select\data\bsm_markers.yaml")
) | ForEach-Object {
  if (Test-Path $_) { Write-Host "   OK:      $_" } else { Write-Host "   MISSING: $_"; $missing = 1 }
}
$GeometryDir = Join-Path $ModelsDir "Geometry"
$ModelXml = Join-Path $OpenCapDir "opensimPipeline\Models\LaiUhlrich2022.osim"
if (Test-Path $ModelXml) {
  $vtp = [regex]::Matches((Get-Content -Raw $ModelXml), '<mesh_file>([^<]+)</mesh_file>') |
    ForEach-Object { $_.Groups[1].Value.Trim() } | Sort-Object -Unique
  $nvtp = 0
  foreach ($f in $vtp) {
    if (Test-Path (Join-Path $GeometryDir $f)) { $nvtp++ } else { Write-Host "   MISSING: $GeometryDir\$f"; $missing = 1 }
  }
  Write-Host "   OK:      bone geometry ($nvtp of $($vtp.Count) .vtp)"
}
if ($missing -ne 0) {
  Write-Host ">> Some files are missing (network or sparse-checkout problem). Re-run this script."
  exit 2
}

Push-Location $RepoRoot
try {
  $MappingPy = $Mapping -replace '\\', '/'
  uv run --no-sync python -c "import numpy as np, opensim; m = np.load(r'$MappingPy'); assert m['triangle_ids'].shape == (6890,); print('   OK:      opensim', opensim.GetVersion()); print('   OK:      mhr2smpl_mapping.npz (6890 SMPL vertices)')"
  if ($LASTEXITCODE -ne 0) { throw "check failed" }
} catch {
  Write-Host "   ERROR:   'import opensim' or the mapping check failed."
  Write-Host "            Try: uv pip install --no-config 'opensim>=4.6'"
  exit 3
} finally {
  Pop-Location
}

Write-Host ""
Write-Host ">> Done. SAM4Dcap Twin is ready."
Write-Host "   GUI: vaila.py -> Markerless 3D -> SAM4Dcap Twin -> OpenSim"
Write-Host "   CLI: uv run --no-sync python -u vaila/sam4dcap_twin.py -i <run folder> --marker-set opencap43 --mass-kg 70"
Write-Host "   3D:  uv run --no-sync python -u vaila/sam4dcap_scene.py -i <processed_sam4dcap_*> --open blender"
exit 0
