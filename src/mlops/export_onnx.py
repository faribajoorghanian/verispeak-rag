import torch
import time
import os
import logging
from speechbrain.pretrained import EncoderClassifier

logging.basicConfig(level=logging.INFO)

def export_model_to_onnx():
    print("\n⏳ Loading PyTorch ECAPA-TDNN model...")
    
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb"
    )
    
    dummy_wav = torch.randn(1, 48000)
    dummy_feats = classifier.mods.compute_features(dummy_wav)
    dummy_feats = classifier.mods.mean_var_norm(dummy_feats, torch.tensor([1.0]))
    
    onnx_path = "pretrained_models/spkrec-ecapa-voxceleb/ecapa_tdnn.onnx"
    
    print("\n⏳ Exporting model to ONNX format... (This might take a minute)")
    start_time = time.time()
    
    try:
        torch.onnx.export(
            classifier.mods.embedding_model,
            dummy_feats,
            onnx_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['features'],
            output_names=['embedding'],
            dynamic_axes={'features': {0: 'batch_size', 1: 'time_steps'},
                          'embedding': {0: 'batch_size'}}
        )
        
        export_time = time.time() - start_time
        file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        
        print("\n" + "="*50)
        print("✅ ONNX EXPORT SUCCESSFUL!")
        print("-" * 50)
        print(f"📁 Saved at: {onnx_path}")
        print(f"⏱️ Export Time: {export_time:.2f} seconds")
        print(f"📦 Model Size: {file_size_mb:.2f} MB")
        print("="*50 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error during ONNX export: {e}")

if __name__ == "__main__":
    export_model_to_onnx()