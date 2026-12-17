#!/usr/bin/env bash
# =============================================================================
# colmap.sh - frames in, COLMAP model ready for training out.
#
#   scripts/colmap.sh /data/plant01
#
# Expects:   /data/plant01/raw/            your (thinned) frames
#            /data/plant01/reference.txt   optional: "image_name X Y Z" camera centres (e.g. robot poses,
#                                          from `python -m src.apw reference`)
# Produces:  /data/plant01/images/         undistorted frames   } what main.py reads
#            /data/plant01/sparse/         cameras/images/points }
#            /data/plant01/sparse_raw/     COLMAP's original model(s), for inspection
#            /data/plant01/sparse_aligned/ with reference.txt: the model moved, turned and scaled
#                                          onto the reference camera centres (alignment.log has the error)
#            /data/plant01/db.db           feature database
#
# Options (environment variables):
#   MATCHER=sequential     (default, best for video frames in order)
#   MATCHER=exhaustive     (unordered photos, or rings of views around a plant; slower, O(n^2))
#   SINGLE_CAMERA=1        (default: all frames come from the same lens)
#   CAMERA_MODEL=SIMPLE_RADIAL  (default; OPENCV for lenses with stronger distortion, e.g. the JetCobot camera)
#   ALIGNMENT_MAX_ERROR=0.02    (reference units, e.g. metres: cameras further off are alignment outliers)
# =============================================================================
set -euo pipefail

SCENE="${1:?usage: colmap.sh <scene folder containing raw/>}"
MATCHER="${MATCHER:-sequential}"
SINGLE_CAMERA="${SINGLE_CAMERA:-1}"
CAMERA_MODEL="${CAMERA_MODEL:-SIMPLE_RADIAL}"
ALIGNMENT_MAX_ERROR="${ALIGNMENT_MAX_ERROR:-0.02}"
RAW="$SCENE/raw"
REFERENCE="$SCENE/reference.txt"

if [ ! -d "$RAW" ]; then
  echo "ERROR: $RAW not found. Put your frames in a folder called 'raw' inside $SCENE."
  echo "       (images/ is reserved: COLMAP's undistorter writes its output there.)"
  exit 1
fi
N_IMG=$(find "$RAW" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
echo "[colmap] $N_IMG images in $RAW, matcher: $MATCHER, camera model: $CAMERA_MODEL"

# The CPU-only COLMAP build would otherwise try OpenGL-based GPU SIFT and fail
# without a display. The option name changed between COLMAP versions; detect it.
# (Capture the help text first: piping straight into `grep -q` can break the pipe
#  and, with pipefail, make the check fail even when the option exists.)
EXTRACT_HELP=$(colmap feature_extractor --help 2>&1 || true)
if [[ "$EXTRACT_HELP" == *"FeatureExtraction.use_gpu"* ]]; then
  EXTRACT_GPU="--FeatureExtraction.use_gpu 0"; MATCH_GPU="--FeatureMatching.use_gpu 0"
else
  EXTRACT_GPU="--SiftExtraction.use_gpu 0";    MATCH_GPU="--SiftMatching.use_gpu 0"
fi

# Start clean: stale databases or models from an earlier run cause confusing results.
rm -rf "$SCENE/db.db" "$SCENE/sparse_raw" "$SCENE/sparse_aligned" "$SCENE/alignment.log" \
       "$SCENE/images" "$SCENE/sparse" "$SCENE/stereo" "$SCENE"/run-colmap-*.sh

echo "[colmap] 1/4 feature extraction"
colmap feature_extractor \
  --database_path "$SCENE/db.db" --image_path "$RAW" \
  --ImageReader.single_camera "$SINGLE_CAMERA" --ImageReader.camera_model "$CAMERA_MODEL" $EXTRACT_GPU

echo "[colmap] 2/4 matching ($MATCHER)"
colmap "${MATCHER}_matcher" --database_path "$SCENE/db.db" $MATCH_GPU

echo "[colmap] 3/4 mapping (camera poses + sparse points)"
mkdir -p "$SCENE/sparse_raw"
colmap mapper --database_path "$SCENE/db.db" --image_path "$RAW" --output_path "$SCENE/sparse_raw"

# COLMAP can split a scene into several disconnected models (0, 1, ...).
# Use the one with the most registered images (largest images.bin).
N_MODELS=$(find "$SCENE/sparse_raw" -mindepth 1 -maxdepth 1 -type d | wc -l)
if [ "$N_MODELS" -eq 0 ]; then
  echo "ERROR: COLMAP could not reconstruct anything. Check overlap, blur and lighting."
  exit 1
fi
BEST=$(for d in "$SCENE"/sparse_raw/*/; do echo "$(stat -c %s "$d/images.bin") $d"; done | sort -nr | head -1 | cut -d' ' -f2)
if [ "$N_MODELS" -gt 1 ]; then
  echo "[colmap] WARNING: $N_MODELS separate models (scene split into pieces, usually a gap in"
  echo "         overlap or a blurry stretch). Using the largest: $BEST"
fi

MODEL="$BEST"
if [ -f "$REFERENCE" ]; then
  # A similarity transform only (move, turn, scale): COLMAP's own geometry is unchanged, it is just
  # expressed in the reference frame, so the trained Gaussians come out in metres in the robot frame.
  echo "[colmap] aligning to the camera centres in $REFERENCE"
  mkdir -p "$SCENE/sparse_aligned"
  colmap model_aligner --input_path "$BEST" --output_path "$SCENE/sparse_aligned" \
    --ref_images_path "$REFERENCE" --ref_is_gps 0 --alignment_type custom \
    --alignment_max_error "$ALIGNMENT_MAX_ERROR" 2>&1 | tee "$SCENE/alignment.log"
  MODEL="$SCENE/sparse_aligned"
fi

echo "[colmap] 4/4 undistortion"
colmap image_undistorter --image_path "$RAW" --input_path "$MODEL" \
  --output_path "$SCENE" --output_type COLMAP

# Log lines start with a timestamp, so take only the number right after "Registered images:".
N_REG=$(colmap model_analyzer --path "$SCENE/sparse" 2>&1 | sed -n 's/.*Registered images: *\([0-9][0-9]*\).*/\1/p' | head -1 || true)
echo "[colmap] done: ${N_REG:-?} of $N_IMG images registered -> $SCENE/images, $SCENE/sparse"
