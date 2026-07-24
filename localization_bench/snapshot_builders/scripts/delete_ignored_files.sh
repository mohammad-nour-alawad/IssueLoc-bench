#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILDER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$BUILDER_DIR/.." && pwd)"
TARGET_DIR="$ROOT_DIR/issue-commit-dataset"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --target-dir)
      TARGET_DIR="${2:-}"
      shift 2
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      echo "Usage: $0 [--dry-run] [--target-dir PATH]" >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "[ERROR] Target dir not found: $TARGET_DIR" >&2
  exit 2
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[INFO] Dry run enabled. No files will be deleted."
fi

FIND_PATTERNS=(
  "png" "jpg" "jpeg" "gif" "bmp" "tiff" "tif" "ico" "svg"
  "pdf" "zip" "gz" "tar" "tgz" "bz2" "7z" "rar"
  "jar" "war" "exe" "dll" "so" "dylib" "bin"
  "mp3" "mp4" "mov" "avi" "mkv" "wav" "webm" "webp"
  "ftz" "glb" "wasm" "fbx" "ttf" "otf"
  "mmdb" "fvecs" "bvecs" "ivecs" "dogi"
  "log" "dmg" "sql" "ipynb" "csv" "tsv" "parquet"
  "ndjson" "feather" "keras" "h5" "pt" "pth"
  "ckpt" "onnx" "pb" "tflite" "safetensors" "model"
  "npy" "npz" "pkl" "joblib" "arrow" "dex" "odgi"
  "sqlite" "lock" "apk" "aasx" "db" "pptx"
  "caffemodel" "usdz" "download"
)

DELETED_COUNT=0

delete_path() {
  local path="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY] $path"
    ((DELETED_COUNT+=1))
    return 0
  fi
  if [[ -d "$path" && ! -L "$path" ]]; then
    rm -rf -- "$path"
  else
    rm -f -- "$path"
  fi
  ((DELETED_COUNT+=1))
}

find_args=()
for ext in "${FIND_PATTERNS[@]}"; do
  find_args+=( -iname "*.${ext}" -o )
done
unset 'find_args[${#find_args[@]}-1]'

while IFS= read -r -d '' path; do
  delete_path "$path"
done < <(
  find "$TARGET_DIR" \
    -type d -name ".git" -prune -o \
    -type f \( "${find_args[@]}" \) \
    -print0
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[INFO] Dry run complete. Matched $DELETED_COUNT paths."
  echo "[INFO] Re-run without --dry-run to delete."
else
  echo "[INFO] Cleanup complete. Deleted $DELETED_COUNT paths."
fi
