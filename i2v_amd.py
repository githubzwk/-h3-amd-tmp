# MiniMax H3 I2V test on ModelScope AMD MI300 (ComfyUI API, no UI clicking)
# Adapted from the Kaggle V6 i2v() helper. Differences vs V6:
# - Diffusion is the OliviaRossi TriPrism TurboFusion w4a8 mixed file (Turbo-Fusion
#   8-step baked in) -> NO Turbo LoRA node; BasicScheduler/BasicGuider use UNETLoader directly.
# - Files live in /mnt/workspace/ComfyUI, UNETLoader/CLIPLoader/VAELoader take bare filenames.
# - Steps = 8, sampler res_multistep, Euler via res_multistep, 832x480, 124 frames (~5.2s).
# Usage (after ComfyUI is READY on 127.0.0.1:8188):
#   /mnt/workspace/venv-h3/bin/python /mnt/workspace/i2v_amd.py [first_frame.jpg] ["prompt"]
# No argument = generated gradient test frame (neutral, proves the pipeline, no real person).
import json, time, uuid, random, urllib.request, urllib.parse, os, shutil, sys

SERVER = "127.0.0.1:8188"
COMFY = "/mnt/workspace/ComfyUI"
WORK = "/mnt/workspace"
DIFFUSION = "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

def stage_input(src):
    os.makedirs(f"{COMFY}/input", exist_ok=True)
    name = os.path.basename(src)
    dst = f"{COMFY}/input/{name}"
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy(src, dst)
    return name

def build_workflow(image_name, prompt, seed, width=832, height=480, length=124, steps=8):
    assert length % 17 == 5, f"length must be 5+17k, got {length}"
    assert width % 32 == 0 and height % 32 == 0
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIFFUSION, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "minimax"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "5": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
            "width": width, "height": height, "length": length, "first_frame": ["5", 0]}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "10": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["6", 0]}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["10", 0], "sampler": ["7", 0],
            "sigmas": ["8", 0], "latent_image": ["6", 1]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        # Video-only first (V3 on Kaggle: video decoded fine, SaveVideo audio mux failed).
        # Re-enable audio by adding "audio": ["13", 0] to node 14 once video-only is proven.
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 24}},
        "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": "minimax-h3-i2v", "format": "mp4", "codec": "h264"}},
        "17": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "h3-decoded-frame"}},
    }

def make_test_frame():
    from PIL import Image, ImageDraw
    p = f"{WORK}/test_first_frame.jpg"
    img = Image.new("RGB", (832, 480))
    px = img.load()
    for y in range(480):
        for x in range(832):
            px[x, y] = (int(255 * x / 832), int(120 + 100 * y / 480), 180)
    d = ImageDraw.Draw(img)
    d.text((40, 200), "MiniMax H3 test - a dog running at sunset", fill=(255, 255, 255))
    img.save(p, quality=92)
    return p

def i2v(image, prompt, seed=123, width=832, height=480, length=124, steps=8):
    image_name = stage_input(image)
    wf = build_workflow(image_name, prompt, seed, width, height, length, steps)
    req = urllib.request.Request(
        f"http://{SERVER}/prompt",
        data=json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode(),
        headers={"Content-Type": "application/json"})
    prompt_id = json.load(urllib.request.urlopen(req))["prompt_id"]
    print(f"queued {prompt_id} | seed {seed} | {width}x{height} {length} frames (~{length/24:.1f}s) | {steps} steps")
    t0 = time.time()
    for _ in range(270):  # up to 45 min
        time.sleep(10)
        try:
            hist = json.load(urllib.request.urlopen(f"http://{SERVER}/history/{prompt_id}"))
        except Exception as e:
            # 2026-12-01 教训：ComfyUI 死掉后每次轮询都 Connection refused，
            # 原来的 continue 会悄悄跳过，连 "...still running" 都不打印，
            # 导致终端 22 分钟零输出。改成：每约 2 分钟打印一次无响应警告。
            if int(time.time() - t0) % 120 < 10:
                print(f"  ...ComfyUI 无响应（{e}），仍在等待")
            continue
        if prompt_id in hist:
            break
        if int(time.time() - t0) % 120 < 10:
            print(f"  ...still running {int(time.time()-t0)//60} min (check comfyui.log)")
    else:
        raise TimeoutError("render timeout - check ComfyUI log tail")
    outs = hist[prompt_id]["outputs"]
    for node_out in outs.values():
        for key in ("videos", "images"):
            for vid in node_out.get(key, []):
                if not vid["filename"].endswith(".mp4"):
                    continue
                fname = vid["filename"]
                q = urllib.parse.urlencode({"filename": fname, "subfolder": vid.get("subfolder", ""), "type": vid.get("type", "output")})
                out_path = f"{WORK}/minimax-h3-i2v.mp4"
                urllib.request.urlretrieve(f"http://{SERVER}/view?{q}", out_path)
                print(f"saved: {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB, {int(time.time()-t0)} s)")
                try:
                    from PIL import Image as _PILImage
                    import numpy as _np
                    imgs17 = outs.get("17", {}).get("images", [])
                    if imgs17:
                        f0 = imgs17[0]
                        q0 = urllib.parse.urlencode({"filename": f0["filename"], "subfolder": f0.get("subfolder", ""), "type": f0.get("type", "output")})
                        png_path = f"{WORK}/h3-decoded-frame0.png"
                        urllib.request.urlretrieve(f"http://{SERVER}/view?{q0}", png_path)
                        arr = _np.asarray(_PILImage.open(png_path).convert("RGB"), dtype=float)
                        print(f"decoded frame0: {png_path} mean RGB {arr.mean(axis=(0, 1)).round(1)} max {arr.max():.0f} (all 0 = decode black; bright frame0 but black mp4 = video encode issue)")
                except Exception as e:
                    print(f"frame0 diagnostic skipped: {e}")
                return out_path
    raise RuntimeError("no mp4 in outputs - check ComfyUI log tail")

if __name__ == "__main__":
    image = sys.argv[1] if len(sys.argv) > 1 else make_test_frame()
    prompt = sys.argv[2] if len(sys.argv) > 2 else "A golden retriever running on a beach at sunset, warm light, gentle motion"
    print(f"first frame: {image}")
    i2v(image, prompt)
