#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEBUG_MODE=0

while (($#)); do
  case "$1" in
    --debug)
      DEBUG_MODE=1
      shift
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: bash scripts/start.sh [--debug]"
      exit 1
      ;;
  esac
done

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required. Install it with 'brew install ffmpeg' on macOS or your package manager on Linux."
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  echo "python is required in the current environment."
  exit 1
fi

cd "$ROOT_DIR"

if [[ "$DEBUG_MODE" == "1" ]]; then
  export QWEN_ASR_DEBUG=1
  echo "Debug mode enabled; intermediate artifacts will be kept under data/work/<task_id>/"
fi

python - <<'PY'
import importlib
import sys

required = ["fastapi", "uvicorn", "torch", "qwen_asr"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("Missing Python packages:", ", ".join(missing))
    print("Install them in your active environment, for example:")
    print("  python -m pip install -e '.[dev,runtime]'")
    sys.exit(1)
PY

mkdir -p data/uploads data/work data/results

exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
