import os
from huggingface_hub import hf_hub_download

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"

repo_id = "speechbrain/spkrec-ecapa-voxceleb"
local_dir = "pretrained_models/spkrec-ecapa-voxceleb"

required_files = [
    "hyperparams.yaml",
    "embedding_model.ckpt",
    "mean_var_norm_emb.ckpt",
    "label_encoder.txt"
]

print("Starting sequential download...\n")

for file_name in required_files:
    print(f"Fetching {file_name}...")
    try:
        hf_hub_download(repo_id=repo_id, filename=file_name, local_dir=local_dir)
        print(f"[SUCCESS] {file_name} downloaded.\n")
    except Exception as e:
        print(f"[FAILED] Could not download {file_name}: {e}\n")