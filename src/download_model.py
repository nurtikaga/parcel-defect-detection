from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parent.parent.parent  # Folder above the repository; this file is in src/.
base = root / ".dssc5113-model-cache"
model = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
patterns = ["model_index.json", "*/config.json", "scheduler/*.json", "tokenizer*/*.json", "tokenizer*/*.txt", "*/*.fp16.safetensors"]
print("Downloading the FP16 SDXL inpainting weights.", flush=True)
checkpoint = snapshot_download(model, revision="115134f363124c53c7d878647567d04daf26e41e", cache_dir=str(base), local_dir=str(base/"sdxl-inpaint"), allow_patterns=patterns, max_workers=6)
print(f"SDXL ready at {checkpoint}", flush=True)

