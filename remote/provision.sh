#!/usr/bin/env bash
# Runs ON the Colab VM (sent over ssh by g4guard). Builds Project Maya, downloads one
# EXL3 build of GLM-5.3-Flash, and starts the OpenAI- and Anthropic-compatible server.
# Safe to run again: every step skips work that is already done.
#
# The build flags, the pack step and the server settings follow Alexey Fateev's launcher
# (github.com/alesha-pro/tools, colab-g4-glm53, MIT). Exit 42 means "this failed for a
# real reason, do not retry the connection".
set -euo pipefail

HF_REPO="$1"; HF_REV="$2"; MODEL_DIR="$3"; CTX="$4"; SPEC_MIN_P="$5"
MODEL_NAME="$6"; MAYA_REF="$7"; PORT="$8"; EXTRA_ENV="${9:-}"; DRAFTER="${10:-1}"

ROOT=/content
MAYA="$ROOT/project-maya"
MODELS="$ROOT/models"
# The DFlash2 drafter is CC BY-NC-ND: non-commercial, and not redistributed by this repo.
# It is downloaded here, at run time, from its author's own page.
DRAFT_URL="https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF/resolve/f3569acb7f9cee95e66d24442d75536eb00ab842/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf"
DRAFT_FILE="$MODELS/dflash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf"

export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
say()  { printf '[vm] %s\n' "$*"; }
die()  { printf '[vm] FAILED: %s\n' "$1" >&2; [ -n "${2:-}" ] && [ -f "$2" ] && tail -n 40 "$2" >&2; exit 42; }

say "1/6 tools"
PYDEPS='import huggingface_hub, jinja2, regex, yaml, tqdm, requests, PIL, psutil, jsonschema'
if ! command -v ninja >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
  { apt-get -qq update && apt-get -qq install -y ninja-build cmake git curl; } >"$ROOT/g4-deps.log" 2>&1 \
    || die "could not install build tools" "$ROOT/g4-deps.log"
fi
if ! python3 -c "$PYDEPS" 2>/dev/null; then
  pip -q install -U huggingface_hub jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" \
    >>"$ROOT/g4-deps.log" 2>&1 || die "could not install Python packages" "$ROOT/g4-deps.log"
fi

say "2/6 Project Maya $MAYA_REF"
if [ ! -f "$MAYA/CMakeLists.txt" ] || [ "$(cat "$MAYA/.g4guard_ref" 2>/dev/null || true)" != "$MAYA_REF" ]; then
  rm -rf "$MAYA"
  git clone --depth 1 --branch "$MAYA_REF" https://github.com/mw00/project-maya.git "$MAYA" >"$ROOT/g4-build.log" 2>&1 \
    || die "could not clone Project Maya at $MAYA_REF" "$ROOT/g4-build.log"
  printf '%s' "$MAYA_REF" >"$MAYA/.g4guard_ref"
fi
if [ ! -x "$MAYA/build/maya" ]; then
  ( cd "$MAYA" \
    && python3 -c 'import setup as S; S.get_llama_cpp()' \
    && cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
         -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda \
         -DSTRATA_GGML_DIR="$MAYA/third_party/llama.cpp" \
    && cmake --build build --target maya -j "$(nproc)" ) >>"$ROOT/g4-build.log" 2>&1 \
    || die "the Maya build failed" "$ROOT/g4-build.log"
fi

say "3/6 weights: $HF_REPO@$HF_REV"
mkdir -p "$MODELS/dflash2" "$MODELS/$MODEL_DIR"
if [ "$DRAFTER" = "1" ] && [ ! -f "$DRAFT_FILE" ]; then
  curl -fSL --retry 3 -o "$DRAFT_FILE.tmp" "$DRAFT_URL" >"$ROOT/g4-draft.log" 2>&1 \
    || die "could not download the DFlash2 drafter" "$ROOT/g4-draft.log"
  mv -f "$DRAFT_FILE.tmp" "$DRAFT_FILE"
fi
if [ ! -f "$MODELS/$MODEL_DIR/.downloaded_ok" ]; then
  for d in "$MODELS"/*; do  # the VM disk holds one build at a time
    [ -d "$d" ] && [ "$(basename "$d")" != "$MODEL_DIR" ] && [ "$(basename "$d")" != "dflash2" ] && rm -rf "$d"
  done
  HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 - "$HF_REPO" "$HF_REV" "$MODELS/$MODEL_DIR" \
    >"$ROOT/g4-download.log" 2>&1 <<'PY' || die "could not download the weights" "$ROOT/g4-download.log"
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], max_workers=8)
PY
  touch "$MODELS/$MODEL_DIR/.downloaded_ok"
fi

say "4/6 pack"
if [ ! -f "$MODELS/$MODEL_DIR/pack/.packed_ok" ]; then
  rm -rf "$MODELS/$MODEL_DIR/pack"
  python3 "$MAYA/tools/exl3_pack.py" --model "$MODELS/$MODEL_DIR" >"$ROOT/g4-pack.log" 2>&1 \
    || die "could not pack the weights" "$ROOT/g4-pack.log"
  touch "$MODELS/$MODEL_DIR/pack/.packed_ok"
fi

say "5/6 server config"
python3 - "$MODELS/$MODEL_DIR/pack" "$CTX" "$SPEC_MIN_P" "$MODEL_NAME" "$PORT" "$EXTRA_ENV" "$DRAFTER" "$DRAFT_FILE" "$MAYA" <<'PY'
import json, sys
pack, ctx, spec_p, name, port, extra, drafter, draft_file, maya = sys.argv[1:10]
ctx = int(ctx)
args = ["--glm-pack", pack, "--max-context", str(ctx), "--vram-reserve-mib", "200", "--glm-ram-resident"]
if drafter == "1":
    args += ["--dflash", draft_file, "--spec-min-p", spec_p]
args += ["--kv", "k8v4"] if ctx <= 131072 else ["--kv", "int8", "--kv-resident", "20480"]
env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0", "MAYA_GLM_PCIE_SHARE": "0.00",
       "MAYA_GLM_CPU_LANE": "18", "MAYA_GLM_NGRAM_DRAFT": "1", "MAYA_GLM_DSA_GRAPHS": "1"}
env.update(dict(kv.split("=", 1) for kv in extra.split() if "=" in kv))
cfg = {"exe": f"{maya}/build/maya", "pack": pack, "tokenizer": f"{pack}/tokenizer", "model": name,
       "model_name": name, "host": "127.0.0.1", "port": int(port), "max_context": ctx, "args": args, "env": env}
json.dump(cfg, open("/content/g4-server.json", "w"), indent=2)
PY

say "6/6 load $MODEL_NAME"
if curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "$MODEL_NAME"; then
  say "already serving"; exit 0
fi
pkill -f "serve/server.py" 2>/dev/null || true
pkill -f "build/maya" 2>/dev/null || true
sleep 1
nohup python3 "$MAYA/serve/server.py" --engine maya --config /content/g4-server.json --host 127.0.0.1 --port "$PORT" \
  >"$ROOT/g4-server.log" 2>&1 </dev/null &
srv=$!
t0=$SECONDS
while :; do
  kill -0 "$srv" 2>/dev/null || die "the server exited while loading" "$ROOT/g4-server.log"
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && break
  [ $((SECONDS - t0)) -ge 900 ] && die "the server was not ready after 900 s" "$ROOT/g4-server.log"
  [ $(( (SECONDS - t0) % 60 )) -lt 3 ] && say "still loading ($((SECONDS - t0)) s)"
  sleep 3
done
say "ready in $((SECONDS - t0)) s"
