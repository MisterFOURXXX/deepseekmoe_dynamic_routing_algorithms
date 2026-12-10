#!/bin/bash
set -euo pipefail

# Resolve directory containing setup.sh
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# ------------------------------------------------------------
# >>>>>>>>>> EDIT ONLY THESE TWO LINES <<<<<<<<<<<<<<<<<<<<<<<
# Empty REPO_ROOT means "the folder this script lives in".
REPO_ROOT="${REPO_ROOT:-$SCRIPT_DIR}"
HF_TOKEN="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"       # paste your token; the placeholder is rejected
# ------------------------------------------------------------

case "$HF_TOKEN" in
  "hf_..."|"") echo "ERROR: set HF_TOKEN at the top of setup.sh." >&2; exit 1 ;;
esac

cd "$REPO_ROOT"
REPO_ROOT_ABS="$(pwd)"

# Derive paths from REPO_ROOT
DATASET_ROOT="$REPO_ROOT_ABS/dataset"
OUTPUT_BASELINE="$REPO_ROOT_ABS/checkpoints/baseline"
OUTPUT_DEEPSEEK_DYNMOE="$REPO_ROOT_ABS/checkpoints/dynmoe_routing"

echo "Resolved REPO_ROOT           = $REPO_ROOT_ABS"
echo "DATASET_ROOT                 = $DATASET_ROOT"
echo "OUTPUT_BASELINE              = $OUTPUT_BASELINE"
echo "OUTPUT_DEEPSEEK_DYNMOE       = $OUTPUT_DEEPSEEK_DYNMOE"
echo "HF_TOKEN                     = ${HF_TOKEN:0:7}... (${#HF_TOKEN} chars)"

export REPO_ROOT_ABS DATASET_ROOT OUTPUT_BASELINE OUTPUT_DEEPSEEK_DYNMOE HF_TOKEN

PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: no python3/python on PATH; cannot update config files." >&2
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import os
import re
import sys

repo = os.environ["REPO_ROOT_ABS"]

DATA_CONFIGS = [
    os.path.join(repo, "source/data_preprocessing/config.py"),
    os.path.join(repo, "revised_source/data_preprocessing/config.py"),
]
TRAIN_CONFIGS = [
    os.path.join(repo, "source/training_utils/config.py"),
    os.path.join(repo, "revised_source/training_utils/config.py"),
]


def py_quote(v: str) -> str:
    """Wrap value as a Python double-quoted string, escaping \\ and \"."""
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def replace_assignment(path: str, name: str, value: str) -> bool:
    """Replace only the `NAME = ...` definition line and verify it on disk."""
    if not os.path.isfile(path):
        print(f"  skip  {name:22s} ({os.path.relpath(path, repo)} not found)")
        return True
    with open(path, "r", encoding="utf-8", newline="") as f:
        src = f.read()
    # [^\r\n]* keeps a CRLF file's \r intact.
    pattern = re.compile(rf"^({re.escape(name)}[ \t]*=[ \t]*)[^\r\n]*", re.MULTILINE)
    new_src, n = pattern.subn(lambda m: m.group(1) + py_quote(value), src)
    if n != 1:
        print(f"  WARN  {name:22s}: {n} matching lines in {path}")
        return False
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new_src)
    with open(path, "r", encoding="utf-8") as f:
        ok = py_quote(value) in f.read()
    print(f"  {'set  ' if ok else 'FAIL '} {name:22s} = {value}  [{os.path.relpath(path, repo)}]")
    return ok


print("\nUpdating config files ...")
ok = True
for p in DATA_CONFIGS:
    ok = replace_assignment(p, "HF_TOKEN", os.environ["HF_TOKEN"]) and ok
    ok = replace_assignment(p, "DATASET_ROOT", os.environ["DATASET_ROOT"]) and ok
    ok = replace_assignment(p, "REPO_ROOT", os.environ["REPO_ROOT_ABS"]) and ok
for p in TRAIN_CONFIGS:
    ok = replace_assignment(p, "OUTPUT_BASELINE", os.environ["OUTPUT_BASELINE"]) and ok
    ok = replace_assignment(p, "OUTPUT_DEEPSEEK_DYNMOE", os.environ["OUTPUT_DEEPSEEK_DYNMOE"]) and ok

if not ok:
    print("\nERROR: one or more config updates failed.", file=sys.stderr)
    sys.exit(1)
print("\nAll config updates verified on disk.")
PY


# Install packages into the interpreter the notebook kernel actually uses.
if [ -z "${TARGET_PY:-}" ]; then
  if [ -x /venv/main/bin/python ]; then
    TARGET_PY=/venv/main/bin/python
  elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    TARGET_PY="${VIRTUAL_ENV}/bin/python"
  elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    TARGET_PY="${CONDA_PREFIX}/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    TARGET_PY="$(command -v python3)"
  else
    TARGET_PY="$(command -v python || true)"
  fi
fi

if [ -z "${TARGET_PY:-}" ] || [ ! -x "$TARGET_PY" ]; then
  echo "ERROR: no Python interpreter found; set TARGET_PY=/path/to/python." >&2
  exit 1
fi

TARGET_PY="$("$TARGET_PY" -c 'import sys; print(sys.executable)')"
echo "Installing into: $TARGET_PY"
"$TARGET_PY" -c 'import sys; print("  Python", sys.version.split()[0])'

if command -v apt-get >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update -qq || echo "warning: apt-get update failed; continuing"
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq || echo "warning: apt-get update failed; continuing"
  fi
fi

PIP_EXTRA=""
STDLIB_DIR="$("$TARGET_PY" -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')"
if [ -f "$STDLIB_DIR/EXTERNALLY-MANAGED" ]; then
  PIP_EXTRA="--break-system-packages"
  echo "note: system Python is externally managed; using --break-system-packages"
fi

pip_install() {
  if [ -n "$PIP_EXTRA" ]; then
    "$TARGET_PY" -m pip install "$PIP_EXTRA" "$@"
  else
    "$TARGET_PY" -m pip install "$@"
  fi
}

pip_install --upgrade pip setuptools wheel

if [ "${FORCE_TORCH_INSTALL:-0}" = "1" ] \
   || ! "$TARGET_PY" -c "import torch" >/dev/null 2>&1; then
  pip_install "torch==2.13.0" "torchvision==0.28.0"
fi

pip_install -r "$REPO_ROOT_ABS/requirements.txt"

# Verify in the exact interpreter the kernel launches, and fail loudly.
"$TARGET_PY" - <<'PY'
import sys

missing = 0
for name in ("datasets", "transformers", "torch"):
    try:
        mod = __import__(name)
    except Exception as exc:
        missing += 1
        print(f"FAIL  {name:12s} {exc}")
    else:
        print(f"OK    {name:12s} {getattr(mod, '__version__', '?')}")

if missing:
    print("ERROR: packages are not importable from the kernel interpreter.",
          file=sys.stderr)
    sys.exit(1)
PY

echo "Environment setup complete!"

exit 0