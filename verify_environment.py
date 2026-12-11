"""Environment, Isolation & Dependency Verification Script.

Validates:
1. Virtual environment isolation (include-system-site-packages = false).
2. Python executable location within project .venv.
3. PyTorch & Torchvision compatibility:
   - 2D Convolution forward pass on synthetic tensor.
   - Torchvision image transformation pipeline (Resize, Flip, ToTensor, Normalize).
4. Full import and functional verification for:
   - OpenCV (cv2)
   - NumPy
   - Pillow (PIL)
   - scikit-image (skimage) with PSNR & SSIM
   - Streamlit
   - Pandas, SciPy, Matplotlib, Seaborn
   - PyYAML, tqdm, huggingface_hub
5. Project structure integrity.
"""

import sys
import os
import subprocess
from pathlib import Path

def main():
    print("=" * 65)
    print("PHASE 1 FINAL VERIFICATION SUITE")
    print("=" * 65)

    errors = []

    # 1. Check Python Executable belongs to .venv
    executable = Path(sys.executable).resolve()
    venv_dir = (Path(__file__).parent / ".venv").resolve()
    print(f"[Check 1/7] Python Executable: {executable}")
    if venv_dir in executable.parents:
        print("            STATUS: VERIFIED (Belongs to project .venv)")
    else:
        err = f"Python executable {executable} does NOT belong to {venv_dir}"
        errors.append(err)
        print(f"            STATUS: FAILED ({err})")

    # 2. Check pyvenv.cfg configuration
    cfg_file = venv_dir / "pyvenv.cfg"
    print(f"[Check 2/7] Configuration: {cfg_file}")
    if cfg_file.exists():
        cfg_content = cfg_file.read_text()
        if "include-system-site-packages = false" in cfg_content:
            print("            STATUS: VERIFIED (include-system-site-packages = false)")
        else:
            err = "pyvenv.cfg does not have include-system-site-packages = false"
            errors.append(err)
            print(f"            STATUS: FAILED ({err})")
    else:
        err = f"pyvenv.cfg not found at {cfg_file}"
        errors.append(err)
        print(f"            STATUS: FAILED ({err})")

    # 3. Run pip check
    print("[Check 3/7] Running: python -m pip check")
    pip_res = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if pip_res.returncode == 0:
        print(f"            OUTPUT: {pip_res.stdout.strip()}")
        print("            STATUS: VERIFIED (No dependency conflicts)")
    else:
        err = f"pip check failed: {pip_res.stderr.strip() or pip_res.stdout.strip()}"
        errors.append(err)
        print(f"            STATUS: FAILED ({err})")

    # 4. PyTorch & Torchvision Tensor and Transform Verification
    print("[Check 4/7] PyTorch & Torchvision Compatibility:")
    try:
        import torch
        import torchvision
        import torchvision.transforms as T
        from PIL import Image

        print(f"            PyTorch Version: {torch.__version__}")
        print(f"            Torchvision Version: {torchvision.__version__}")
        print(f"            CUDA Available: {torch.cuda.is_available()}")

        # Tensor operation: 2D Convolution on (batch, channel, height, width)
        x = torch.randn(2, 3, 256, 256)
        conv = torch.nn.Conv2d(3, 64, kernel_size=3, padding=1)
        out = conv(x)
        assert out.shape == (2, 64, 256, 256), f"Unexpected conv shape {out.shape}"
        print(f"            Tensor Conv2d pass: (2, 3, 256, 256) -> {list(out.shape)} OK")

        # Torchvision transformation pipeline
        dummy_img = Image.new("RGB", (256, 256), color=(60, 120, 180))
        pipeline = T.Compose([
            T.Resize((128, 128)),
            T.RandomHorizontalFlip(p=1.0),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        transformed = pipeline(dummy_img)
        assert transformed.shape == (3, 128, 128), f"Unexpected transform shape {transformed.shape}"
        print(f"            Torchvision Transform (Resize, Flip, Tensor, Norm): {list(transformed.shape)} OK")
        print("            STATUS: VERIFIED")
    except Exception as e:
        err = f"PyTorch/Torchvision error: {e}"
        errors.append(err)
        print(f"            STATUS: FAILED ({err})")

    # 5. Core Image Processing & Frontend Libraries
    print("[Check 5/7] Core Vision & Frontend Imports:")
    try:
        import cv2
        import numpy as np
        import PIL
        import skimage
        from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
        import streamlit as st

        print(f"            OpenCV: {cv2.__version__}")
        print(f"            NumPy: {np.__version__}")
        print(f"            Pillow: {PIL.__version__}")
        print(f"            scikit-image: {skimage.__version__}")
        print(f"            Streamlit: {st.__version__}")

        # Test Laplacian variance (sharpness metric required in PRD Section 4)
        test_img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
        lap_var = cv2.Laplacian(test_img, cv2.CV_64F).var()
        noisy_img = np.clip(test_img.astype(np.float32) + 15.0, 0, 255).astype(np.uint8)
        p_val = psnr(test_img, noisy_img, data_range=255)
        s_val = ssim(test_img, noisy_img, channel_axis=2, data_range=255)

        assert lap_var >= 0, "Laplacian calculation failed"
        assert p_val > 0, "PSNR calculation failed"
        assert s_val > 0, "SSIM calculation failed"
        print(f"            Vision Metrics (Laplacian={lap_var:.2f}, PSNR={p_val:.2f}dB, SSIM={s_val:.4f}) OK")
        print("            STATUS: VERIFIED")
    except Exception as e:
        err = f"Vision/Frontend import error: {e}"
        errors.append(err)
        print(f"            STATUS: FAILED ({err})")

    # 6. Scientific, Data & Utility Libraries
    print("[Check 6/7] Scientific & Utility Libraries:")
    try:
        import pandas as pd
        import scipy
        import matplotlib
        import seaborn as sns
        import yaml
        import tqdm
        import requests
        import huggingface_hub

        print(f"            Pandas: {pd.__version__}")
        print(f"            SciPy: {scipy.__version__}")
        print(f"            Matplotlib: {matplotlib.__version__}")
        print(f"            Seaborn: {sns.__version__}")
        print(f"            PyYAML: {yaml.__version__}")
        print(f"            tqdm: {tqdm.__version__}")
        print(f"            requests: {requests.__version__}")
        print(f"            huggingface_hub: {huggingface_hub.__version__}")
        print("            STATUS: VERIFIED")
    except Exception as e:
        err = f"Scientific/Utility import error: {e}"
        errors.append(err)
        print(f"            STATUS: FAILED ({err})")

    # 7. Safeguard & Directory Verification
    print("[Check 7/7] Safeguards & Dataset Status:")
    raw_dir = Path("data/raw/NWPU-RESISC45")
    raw_files = [f for f in raw_dir.glob("*") if f.name != ".gitkeep"]
    models_dir = Path("models")
    model_files = [f for f in models_dir.glob("*.pth")]

    print(f"            Raw dataset images present: {len(raw_files)} (Should be 0)")
    print(f"            Trained models present: {len(model_files)} (Should be 0)")

    if len(raw_files) > 0:
        err = f"Dataset was downloaded prematurely ({len(raw_files)} files found)"
        errors.append(err)
    if len(model_files) > 0:
        err = f"Trained model files found prematurely ({len(model_files)} files found)"
        errors.append(err)

    if not errors:
        print("            STATUS: VERIFIED (Safeguards intact)")

    print("=" * 65)
    if not errors:
        print("ALL VERIFICATION CHECKS PASSED SUCCESSFULLY (0 ERRORS)")
        print("=" * 65)
        return 0
    else:
        print(f"VERIFICATION FAILED WITH {len(errors)} ERROR(S):")
        for e in errors:
            print(f"  - {e}")
        print("=" * 65)
        return 1

if __name__ == "__main__":
    sys.exit(main())
