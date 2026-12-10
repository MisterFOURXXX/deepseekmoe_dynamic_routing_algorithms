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

# Install packages
sudo apt-get update -qq
pip uninstall -y transformers torch tokenizers torchvision torchaudio huggingface-hub
pip install --upgrade pip setuptools wheel
pip install torch==2.13.0 torchvision==0.28.0
pip install -r requirements.txt
echo "Environment setup complete!"

exit 0