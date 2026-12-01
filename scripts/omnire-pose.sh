#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" != 4 ]]; then
    echo 'Usage: bash scripts/omnire-pose.sh RAW_ROOT PROCESSED_ROOT SCENE SMPL_NEUTRAL.pkl' >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
raw="$(realpath "$1")"
mkdir -p "$2"
processed="$(realpath "$2")"
scene="$3"
smpl="$(realpath "$4")"
if [[ ! "$scene" =~ ^[0-9]{3}$ || ! -f "$smpl" ]]; then
    echo 'Supply a three-digit scene ID and the licensed SMPL Neutral model.' >&2
    exit 2
fi
source "$repo/.deps/pose-env/activate-research"
cd "$repo/.deps/omnire"
for patch in "$repo/omnire-tracker-memory.patch" "$repo/omnire-headless-preview.patch"; do
    if ! git apply --reverse --check "$patch" 2>/dev/null; then
        git apply "$patch"
    fi
done
mkdir -p smpl_models
ln -sfn "$smpl" smpl_models/SMPL_NEUTRAL.pkl
hmr_cache="$(python -c 'from third_party.Humans4D.hmr2.configs import CACHE_DIR_4DHUMANS; print(CACHE_DIR_4DHUMANS)')"
phalp_cache="$(python -c 'from phalp.configs.base import CACHE_DIR; print(CACHE_DIR)')"
phalp_models="$phalp_cache/phalp/3D/models/smpl"
mkdir -p "$hmr_cache/data/smpl" "$phalp_models"
ln -sfn "$smpl" "$hmr_cache/data/smpl/SMPL_NEUTRAL.pkl"
# PHALP checks its own cache before attempting the obsolete SMPL download.
ln -sfn "$smpl" "$phalp_models/SMPL_NEUTRAL.pkl"
# The Berkeley host of hmr2_data.tar.gz answers 403 since 2026-11-29. The authors' Hugging Face Space
# holds the same released checkpoint and the files load_hmr2 reads; download_models() skips its
# download once a file named hmr2_data.tar.gz exists, so an empty archive stands in for it.
hmr_ckpt="logs/train/multiruns/hmr2/0/checkpoints/epoch=35-step=1000000.ckpt"
hmr_sha256="c9ea09c834161468638c9de7a782c614e300c622709bf52967274c543ec72fcf"
if [[ ! -s "$hmr_cache/$hmr_ckpt" ]]; then
    hmr_mirror="https://huggingface.co/spaces/brjathu/HMR2.0/resolve/main"
    for file in "$hmr_ckpt" logs/train/multiruns/hmr2/0/model_config.yaml \
        logs/train/multiruns/hmr2/0/dataset_config.yaml data/SMPL_to_J19.pkl data/smpl_mean_params.npz; do
        mkdir -p "$(dirname "$hmr_cache/$file")"
        curl -fL --retry 5 --retry-delay 10 -o "$hmr_cache/$file.part" "$hmr_mirror/$file"
        mv -f "$hmr_cache/$file.part" "$hmr_cache/$file"
    done
    echo "$hmr_sha256  $hmr_cache/$hmr_ckpt" | sha256sum -c -
fi
[[ -e "$hmr_cache/hmr2_data.tar.gz" ]] || tar -czf "$hmr_cache/hmr2_data.tar.gz" -T /dev/null
stage="$(mktemp -d "${TMPDIR:-/tmp}/pandaset-pose-$scene.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
# The one-worker converter passes scene IDs directly. Use its normal converter with padded IDs.
python - "$raw" "$stage" "$scene" <<'PY'
import runpy
import sys

from pandaset.annotations import Cuboids

# The pinned devkit scans for .pkl, while the staged PandaSet stores .pkl.gz.
Cuboids._data_file_extension = property(lambda self: "pkl.gz")
raw, stage, scene = sys.argv[1:]
sys.argv[1:] = [
    "--dataset", "pandaset", "--data_root", raw, "--target_dir", stage,
    "--scene_ids", scene, "--workers", "2", "--process_keys", "images", "calib", "pose", "objects",
]
runpy.run_module("datasets.preprocess", run_name="__main__")
PY
# The pinned 4D-Humans loader reads its released Lightning checkpoints with Python config objects.
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python - "$stage" "$scene" <<'PY'
import builtins
import inspect
import runpy
import sys

import numpy as np

# Licensed SMPL pickles can load legacy Chumpy values under the pose runtime.
for name in ("bool", "int", "float", "complex", "object", "str"):
    vars(np).setdefault(name, getattr(builtins, name))
vars(np).setdefault("unicode", str)
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

from research.pose_memory import limit_vitdet_workspace

limit_vitdet_workspace()
# OmniRe only matches 4D-Humans to people inside fixed limits. Rebuild its PandaSet module with the limits
# from the environment (defaults are the originals) so more pedestrians can receive their own pose.
import importlib
import os

utils = importlib.import_module("datasets.pandaset.pandaset_human_utils")
source = inspect.getsource(utils)
limits = {
    "W * H * (0.03)**2": f"W * H * ({float(os.environ.get('POSE_MIN_SIDE_FRAC', 0.03))!r})**2",
    "cam2world[:3, 3]) > 40": f"cam2world[:3, 3]) > {float(os.environ.get('POSE_MAX_DISTANCE_M', 40))!r}",
    "new_area / original_area < 1/3": f"new_area / original_area < {float(os.environ.get('POSE_MIN_VISIBLE_FRAC', 1 / 3))!r}",
}
for old, new in limits.items():
    if source.count(old) != 1:
        raise SystemExit(f"pandaset_human_utils.py no longer contains exactly one {old!r}")
    source = source.replace(old, new)
exec(compile(source, utils.__file__, "exec"), vars(utils))
print("OmniRe pose limits:", "; ".join(limits.values()), flush=True)
stage, scene = sys.argv[1:]
sys.argv[1:] = ["--dataset", "pandaset", "--data_root", stage, "--scene_ids", scene]
runpy.run_module("datasets.tools.humanpose_process", run_name="__main__")
PY
test -s "$stage/$scene/humanpose/smpl.pkl"
mkdir -p "$processed/$scene/instances" "$processed/$scene/humanpose"
for file in instances/instances_info.json humanpose/smpl.pkl; do
    target="$processed/$scene/$file"
    cp "$stage/$scene/$file" "$target.part"
    mv -f "$target.part" "$target"
done
