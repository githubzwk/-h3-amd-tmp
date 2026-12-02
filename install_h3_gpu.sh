#!/usr/bin/env bash
# MiniMax H3 (OliviaRossi TriPrism TurboFusion, w4a8 mixed) on ModelScope GPU env (NVIDIA, CUDA)
# Run INSIDE the ModelScope GPU Notebook terminal, after Start -> Running.
# All work lives in /mnt/workspace (persistent, 100GB quota). No Docker, no systemd.
# ComfyUI v0.33.1 commit 72865f4f, venv --system-site-packages reusing system CUDA torch.
# Same 4 model files and same i2v test script as the AMD build; only the torch stack differs.
set -euo pipefail
WORK=/mnt/workspace
COMFY=$WORK/ComfyUI
VENV=$WORK/venv-h3
MIRROR=https://mirrors.aliyun.com/pypi/simple/

echo "== 0. environment =="
pwd; whoami; python3 --version
python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "disk used in /mnt/workspace (quota 100GB, df lies - it shows the cluster):"
du -sh "$WORK"
FREE_GB=$(python3 -c "import shutil; print(shutil.disk_usage('$WORK').free // 10**9)")
echo "free (filesystem view): ${FREE_GB}GB - need at least 40GB free before downloading ~34GB of models"
[ "$FREE_GB" -ge 40 ] || { echo "STOP: not enough free space, clear /mnt/workspace first"; exit 1; }

echo "== 1. ComfyUI v0.33.1 (commit 72865f4f) =="
mkdir -p "$COMFY"
if [ ! -f "$COMFY/main.py" ]; then
  git -C "$COMFY" init -q 2>/dev/null || true
  git -C "$COMFY" remote add origin https://github.com/comfyanonymous/ComfyUI 2>/dev/null || true
  if git -C "$COMFY" fetch -q --depth 1 origin 72865f4f 2>/dev/null; then
    git -C "$COMFY" checkout -q --force FETCH_HEAD
  elif git -C "$COMFY" fetch -q --depth 1 origin v0.33.1 2>/dev/null; then
    git -C "$COMFY" checkout -q --force FETCH_HEAD
  else
    echo "git fetch failed, falling back to codeload tarball (works in this env)"
    curl -L -o /tmp/comfyui-v0.33.1.tar.gz https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/refs/tags/v0.33.1
    tar -xzf /tmp/comfyui-v0.33.1.tar.gz -C "$COMFY" --strip-components=1
    rm -f /tmp/comfyui-v0.33.1.tar.gz
  fi
fi
[ -f "$COMFY/main.py" ] || { echo "STOP: ComfyUI code not present"; exit 1; }
echo "ComfyUI code OK: $COMFY/main.py"

echo "== 2. venv reusing system CUDA torch =="
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA torch not visible in venv'; print('venv torch OK:', torch.__version__)"
# Strip ONLY the exact torch lines from requirements BEFORE install, or pip will pull a different torch.
# NOTE: the pattern must not match torchsde (line 5 of requirements.txt) - ComfyUI needs it.
grep -viE '^(torch|torchvision|torchaudio)([[:space:]]|[=<>!~]|$)' "$COMFY/requirements.txt" > /tmp/comfy-req-no-torch.txt
"$VENV/bin/pip" install -q -i "$MIRROR" -r /tmp/comfy-req-no-torch.txt
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'torch broken after pip install'; print('torch still CUDA OK:', torch.__version__)"

echo "== 3. models from ModelScope hub (HF is unreachable in this env) =="
"$VENV/bin/pip" install -q -i "$MIRROR" modelscope
"$VENV/bin/python" - "$WORK" <<'PYEOF'
import os, sys, hashlib
from modelscope import snapshot_download
work = sys.argv[1]
def get(model_id, filename, dest):
    # snapshot_download with allow_file_pattern downloads only the named file
    d = snapshot_download(model_id=model_id, allow_file_pattern=[filename])
    src = os.path.join(d, filename)
    os.makedirs(dest, exist_ok=True)
    dst = os.path.join(dest, os.path.basename(filename))
    if os.path.abspath(src) != os.path.abspath(dst):
        import shutil; shutil.copy(src, dst)
    return dst
def check(path, expect_bytes):
    got = os.path.getsize(path)
    print(f"{got/1e9:.2f} GB  {path}")
    assert abs(got - expect_bytes) < 0.4e9, f"size mismatch: {got} vs {expect_bytes}"
FILES = [
    ("OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion",
     "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors",
     f"{work}/ComfyUI/models/diffusion_models", 12628159000),
    ("Comfy-Org/MiniMax-H3",
     "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
     f"{work}/ComfyUI/models/text_encoders", 15687142551),
    ("Comfy-Org/MiniMax-H3",
     "vae/minimax_h3_video_vae_fp16.safetensors",
     f"{work}/ComfyUI/models/vae", 5207808496),
    ("Comfy-Org/MiniMax-H3",
     "vae/minimax_h3_audio_vae_fp32.safetensors",
     f"{work}/ComfyUI/models/vae", 605254808),
]
for model_id, fname, dest, expect in FILES:
    p = get(model_id, fname, dest)
    check(p, expect)
# SHA256 of the diffusion file (must start ec237d8f)
diff = f"{work}/ComfyUI/models/diffusion_models/Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors"
h = hashlib.sha256()
with open(diff, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print("diffusion sha256:", h.hexdigest())
assert h.hexdigest().startswith("ec237d8f"), "diffusion SHA mismatch - re-download"
print("models OK")
PYEOF

echo "== 4. start script =="
cat > "$WORK/start_comfyui.sh" <<'EOF'
#!/usr/bin/env bash
# Run: bash /mnt/workspace/start_comfyui.sh  (keeps running in this terminal)
cd /mnt/workspace/ComfyUI
/mnt/workspace/venv-h3/bin/python main.py --listen 127.0.0.1 --port 8188
EOF
# NOTE: no --disable-comfy-compiler - ComfyUI v0.33.1 rejects that flag.
# NOTE: no --disable-pinned-memory here (that was an AMD/ROCm workaround); CUDA keeps the default.
chmod +x "$WORK/start_comfyui.sh"
echo "DONE. Start ComfyUI with: bash $WORK/start_comfyui.sh"
echo "Then run the I2V test in another terminal: /mnt/workspace/venv-h3/bin/python $WORK/i2v_amd.py [first_frame.jpg] [\"prompt\"]"
echo "If sampling OOMs on 24GB VRAM, restart ComfyUI with --lowvram added to the start command."
