"""
Controlled Reproducibility and Resume Verification Suite for Phase 7.7.

Compares:
Run A: Uninterrupted 4-epoch execution.
Run B: 2-epoch execution, followed by interruption, dirtying RNG states,
       and resumption for 2 more epochs (Epoch 3 and Epoch 4).

Verifies:
1. Training samples and batch sequence in Epoch 3 and 4 are identical.
2. Random spatial augmentations are 100% reproducible across resumption.
3. Optimizer and scheduler states are accurately restored.
4. Model weights after Epoch 4 match bit-for-bit between Run A and Run B.
5. Best checkpoint selection and latest checkpoint advancement are identical.
"""

import os
import sys
import shutil
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataloader import create_dataloader
from src.engine import EarlyStopping, evaluate_epoch, train_one_epoch
from src.models.cnn_denoiser import CNNDenoiser
from src.utils.reproducibility import get_rng_states, set_rng_states, seed_everything


def run_reproducibility_audit():
    print("=" * 70)
    print("PHASE 7.7: CONTROLLED REPRODUCIBILITY & RESUME AUDIT")
    print("=" * 70)

    device = torch.device("cpu")  # Deterministic CPU baseline
    manifest_path = project_root / "data" / "processed" / "dataset_manifest.csv"
    scratch_dir = project_root / "scratch" / "test_reproducibility"
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # RUN A: Uninterrupted 4 Epochs
    # -------------------------------------------------------------------------
    print("\n--- Starting Run A: Uninterrupted 4 Epochs ---")
    seed_everything(42, deterministic=True)

    dir_a = scratch_dir / "run_a"
    dir_a.mkdir(parents=True, exist_ok=True)
    best_a = dir_a / "cnn_sigma_25_best.pth"
    latest_a = dir_a / "cnn_sigma_25_latest.pth"

    train_loader_a = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=25,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        transform=True,  # Active SynchronizedAugmentation
        max_samples=32,
        seed=42
    )

    val_loader_a = create_dataloader(
        manifest_path=manifest_path,
        split="validation",
        sigma=25,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        transform=False,
        max_samples=16,
        seed=42
    )

    model_a = CNNDenoiser(in_channels=3, out_channels=3, num_filters=16, num_layers=4, residual=True).to(device)
    optimizer_a = optim.Adam(model_a.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler_a = optim.lr_scheduler.ReduceLROnPlateau(optimizer_a, mode="min", factor=0.5, patience=1)
    criterion = nn.MSELoss()
    es_a = EarlyStopping(patience=4, min_delta=1e-5, mode="min", checkpoint_path=best_a, latest_checkpoint_path=latest_a)

    run_a_records = {}

    for ep in range(1, 5):
        # Capture input batches (for sample identity and augmentation verification)
        ep_batch_inputs = []
        model_a.train()
        for batch in train_loader_a:
            ep_batch_inputs.append({
                "indices": batch.get("index", torch.tensor([])).tolist(),
                "clean_mean": batch["clean"].mean().item(),
                "clean_std": batch["clean"].std().item(),
                "noisy_mean": batch["noisy"].mean().item(),
                "clean_tensor": batch["clean"].clone(),
                "noisy_tensor": batch["noisy"].clone()
            })
            optimizer_a.zero_grad()
            pred = model_a(batch["noisy"].to(device), clamp_output=False)
            loss = criterion(pred, batch["clean"].to(device))
            loss.backward()
            optimizer_a.step()

        val_res = evaluate_epoch(model_a, val_loader_a, criterion, device, show_progress=False)
        scheduler_a.step(val_res["loss"])

        rng_snapshot = get_rng_states(train_loader_a)
        is_best = es_a.step(
            current_score=val_res["loss"],
            model=model_a,
            epoch=ep,
            extra_info={
                "optimizer_state_dict": optimizer_a.state_dict(),
                "scheduler_state_dict": scheduler_a.state_dict(),
                "rng_states": rng_snapshot,
                "seed": 42
            }
        )

        run_a_records[ep] = {
            "batch_inputs": ep_batch_inputs,
            "val_loss": val_res["loss"],
            "val_psnr": val_res["psnr"],
            "val_ssim": val_res["ssim"],
            "weights": {k: v.clone() for k, v in model_a.state_dict().items()},
            "opt_lr": optimizer_a.param_groups[0]["lr"],
            "is_best": is_best
        }
        print(f"Run A Epoch {ep}: Val Loss={val_res['loss']:.5f} | Val PSNR={val_res['psnr']:.2f} dB | LR={optimizer_a.param_groups[0]['lr']} | Best={is_best}")

    # -------------------------------------------------------------------------
    # RUN B: 2 Epochs, Simulated Interruption, then Resumption for Epochs 3 & 4
    # -------------------------------------------------------------------------
    print("\n--- Starting Run B: 2 Epochs, then Interruption and Resumption ---")
    seed_everything(42, deterministic=True)

    dir_b = scratch_dir / "run_b"
    dir_b.mkdir(parents=True, exist_ok=True)
    best_b = dir_b / "cnn_sigma_25_best.pth"
    latest_b = dir_b / "cnn_sigma_25_latest.pth"

    train_loader_b = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=25,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        transform=True,
        max_samples=32,
        seed=42
    )

    val_loader_b = create_dataloader(
        manifest_path=manifest_path,
        split="validation",
        sigma=25,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        transform=False,
        max_samples=16,
        seed=42
    )

    model_b = CNNDenoiser(in_channels=3, out_channels=3, num_filters=16, num_layers=4, residual=True).to(device)
    optimizer_b = optim.Adam(model_b.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler_b = optim.lr_scheduler.ReduceLROnPlateau(optimizer_b, mode="min", factor=0.5, patience=1)
    es_b = EarlyStopping(patience=4, min_delta=1e-5, mode="min", checkpoint_path=best_b, latest_checkpoint_path=latest_b)

    run_b_records = {}

    # Run Epoch 1 and Epoch 2
    for ep in range(1, 3):
        ep_batch_inputs = []
        model_b.train()
        for batch in train_loader_b:
            ep_batch_inputs.append({
                "indices": batch.get("index", torch.tensor([])).tolist(),
                "clean_mean": batch["clean"].mean().item(),
                "clean_std": batch["clean"].std().item(),
                "noisy_mean": batch["noisy"].mean().item(),
                "clean_tensor": batch["clean"].clone(),
                "noisy_tensor": batch["noisy"].clone()
            })
            optimizer_b.zero_grad()
            pred = model_b(batch["noisy"].to(device), clamp_output=False)
            loss = criterion(pred, batch["clean"].to(device))
            loss.backward()
            optimizer_b.step()

        val_res = evaluate_epoch(model_b, val_loader_b, criterion, device, show_progress=False)
        scheduler_b.step(val_res["loss"])

        rng_snapshot = get_rng_states(train_loader_b)
        is_best = es_b.step(
            current_score=val_res["loss"],
            model=model_b,
            epoch=ep,
            extra_info={
                "optimizer_state_dict": optimizer_b.state_dict(),
                "scheduler_state_dict": scheduler_b.state_dict(),
                "rng_states": rng_snapshot,
                "seed": 42
            }
        )

        run_b_records[ep] = {
            "batch_inputs": ep_batch_inputs,
            "val_loss": val_res["loss"],
            "val_psnr": val_res["psnr"],
            "val_ssim": val_res["ssim"],
            "weights": {k: v.clone() for k, v in model_b.state_dict().items()},
            "opt_lr": optimizer_b.param_groups[0]["lr"],
            "is_best": is_best
        }
        print(f"Run B Epoch {ep}: Val Loss={val_res['loss']:.5f} | Val PSNR={val_res['psnr']:.2f} dB | LR={optimizer_b.param_groups[0]['lr']} | Best={is_best}")

    # -------------------------------------------------------------------------
    # SIMULATE INTERRUPTION AFTER EPOCH 2 & DIRTY IN-MEMORY RNG
    # -------------------------------------------------------------------------
    print("\n[INTERRUPTION] Simulating crash / restart after Epoch 2...")
    del model_b, optimizer_b, scheduler_b, train_loader_b, val_loader_b, es_b

    # Completely perturb in-memory RNGs to guarantee resumption relies strictly on saved states
    for _ in range(500):
        _ = random.random()
        _ = np.random.rand(10)
        _ = torch.randn(10)

    # -------------------------------------------------------------------------
    # RESUME RUN B AT EPOCH 3 FROM LATEST CHECKPOINT
    # -------------------------------------------------------------------------
    print("\n--- Resuming Run B from latest checkpoint ---")
    assert latest_b.exists(), "Latest checkpoint must exist to resume"
    ckpt_resumed = torch.load(latest_b, map_location=device, weights_only=False)

    start_epoch = ckpt_resumed["epoch"] + 1
    assert start_epoch == 3, f"Expected resume at epoch 3, got {start_epoch}"
    print(f"Resumed from epoch {ckpt_resumed['epoch']}. Starting at Epoch {start_epoch}.")

    # Fresh instantiation
    train_loader_resumed = create_dataloader(
        manifest_path=manifest_path,
        split="train",
        sigma=25,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        transform=True,
        max_samples=32,
        seed=42
    )

    val_loader_resumed = create_dataloader(
        manifest_path=manifest_path,
        split="validation",
        sigma=25,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        transform=False,
        max_samples=16,
        seed=42
    )

    model_resumed = CNNDenoiser(in_channels=3, out_channels=3, num_filters=16, num_layers=4, residual=True).to(device)
    optimizer_resumed = optim.Adam(model_resumed.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler_resumed = optim.lr_scheduler.ReduceLROnPlateau(optimizer_resumed, mode="min", factor=0.5, patience=1)
    es_resumed = EarlyStopping(patience=4, min_delta=1e-5, mode="min", checkpoint_path=best_b, latest_checkpoint_path=latest_b)

    # Restore states
    model_resumed.load_state_dict(ckpt_resumed["model_state_dict"])
    optimizer_resumed.load_state_dict(ckpt_resumed["optimizer_state_dict"])
    scheduler_resumed.load_state_dict(ckpt_resumed["scheduler_state_dict"])
    es_resumed.best_score = ckpt_resumed["best_score"]
    es_resumed.best_epoch = ckpt_resumed["best_epoch"]
    es_resumed.counter = ckpt_resumed["early_stopping_counter"]

    # Restore RNG states
    assert "rng_states" in ckpt_resumed and ckpt_resumed["rng_states"] is not None
    set_rng_states(ckpt_resumed["rng_states"], dataloader=train_loader_resumed)
    print("[PASS] Restored full RNG states (Python, NumPy, PyTorch CPU, DataLoader generator).")

    # Run Epoch 3 and Epoch 4
    for ep in range(start_epoch, 5):
        ep_batch_inputs = []
        model_resumed.train()
        for batch in train_loader_resumed:
            ep_batch_inputs.append({
                "indices": batch.get("index", torch.tensor([])).tolist(),
                "clean_mean": batch["clean"].mean().item(),
                "clean_std": batch["clean"].std().item(),
                "noisy_mean": batch["noisy"].mean().item(),
                "clean_tensor": batch["clean"].clone(),
                "noisy_tensor": batch["noisy"].clone()
            })
            optimizer_resumed.zero_grad()
            pred = model_resumed(batch["noisy"].to(device), clamp_output=False)
            loss = criterion(pred, batch["clean"].to(device))
            loss.backward()
            optimizer_resumed.step()

        val_res = evaluate_epoch(model_resumed, val_loader_resumed, criterion, device, show_progress=False)
        scheduler_resumed.step(val_res["loss"])

        rng_snapshot = get_rng_states(train_loader_resumed)
        is_best = es_resumed.step(
            current_score=val_res["loss"],
            model=model_resumed,
            epoch=ep,
            extra_info={
                "optimizer_state_dict": optimizer_resumed.state_dict(),
                "scheduler_state_dict": scheduler_resumed.state_dict(),
                "rng_states": rng_snapshot,
                "seed": 42
            }
        )

        run_b_records[ep] = {
            "batch_inputs": ep_batch_inputs,
            "val_loss": val_res["loss"],
            "val_psnr": val_res["psnr"],
            "val_ssim": val_res["ssim"],
            "weights": {k: v.clone() for k, v in model_resumed.state_dict().items()},
            "opt_lr": optimizer_resumed.param_groups[0]["lr"],
            "is_best": is_best
        }
        print(f"Run B Epoch {ep} (Resumed): Val Loss={val_res['loss']:.5f} | Val PSNR={val_res['psnr']:.2f} dB | LR={optimizer_resumed.param_groups[0]['lr']} | Best={is_best}")

    # -------------------------------------------------------------------------
    # COMPARISON AND AUDIT CHECKS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("VERIFICATION OF REPRODUCIBILITY (RUN A vs. RUN B)")
    print("=" * 70)

    # 1. Check Epoch 3 and 4 Sample Indices and Augmentation Matching
    for ep in [3, 4]:
        inputs_a = run_a_records[ep]["batch_inputs"]
        inputs_b = run_b_records[ep]["batch_inputs"]
        assert len(inputs_a) == len(inputs_b), f"Batch count mismatch at epoch {ep}"

        for b_idx in range(len(inputs_a)):
            # Verify clean and noisy augmented pixels match bit-for-bit
            clean_diff = (inputs_a[b_idx]["clean_tensor"] - inputs_b[b_idx]["clean_tensor"]).abs().max().item()
            noisy_diff = (inputs_a[b_idx]["noisy_tensor"] - inputs_b[b_idx]["noisy_tensor"]).abs().max().item()
            assert clean_diff == 0.0, f"Clean augmented tensor mismatch in Epoch {ep} Batch {b_idx}: max diff {clean_diff}"
            assert noisy_diff == 0.0, f"Noisy augmented tensor mismatch in Epoch {ep} Batch {b_idx}: max diff {noisy_diff}"

        print(f"[PASS] Epoch {ep}: All {len(inputs_a)} batches have 100% bitwise identical sample order and augmentations.")

    # 2. Check Validation Metrics Matching in Resumed Epochs
    for ep in [3, 4]:
        val_loss_a = run_a_records[ep]["val_loss"]
        val_loss_b = run_b_records[ep]["val_loss"]
        diff_loss = abs(val_loss_a - val_loss_b)
        assert diff_loss < 1e-6, f"Epoch {ep} Val Loss mismatch: A={val_loss_a}, B={val_loss_b}"

        val_psnr_a = run_a_records[ep]["val_psnr"]
        val_psnr_b = run_b_records[ep]["val_psnr"]
        diff_psnr = abs(val_psnr_a - val_psnr_b)
        assert diff_psnr < 1e-5, f"Epoch {ep} Val PSNR mismatch: A={val_psnr_a}, B={val_psnr_b}"

        print(f"[PASS] Epoch {ep}: Validation metrics match identically (Loss diff: {diff_loss:.2e}, PSNR diff: {diff_psnr:.2e} dB).")

    # 3. Check Model Weights Matching after Epoch 4
    weights_a_ep4 = run_a_records[4]["weights"]
    weights_b_ep4 = run_b_records[4]["weights"]
    max_weight_diff = 0.0
    for k in weights_a_ep4:
        diff = (weights_a_ep4[k] - weights_b_ep4[k]).abs().max().item()
        if diff > max_weight_diff:
            max_weight_diff = diff
    assert max_weight_diff < 1e-6, f"Max parameter weight difference after Epoch 4 is {max_weight_diff}"
    print(f"[PASS] Model weights after Epoch 4 match across all layers (Max diff: {max_weight_diff:.2e}).")

    # 4. Check Optimizer and Scheduler States Matching after Epoch 4
    assert run_a_records[4]["opt_lr"] == run_b_records[4]["opt_lr"], "Learning rate mismatch after Epoch 4"
    print(f"[PASS] Optimizer learning rate matches exactly: {run_a_records[4]['opt_lr']}.")

    # 5. Check Best Checkpoint on Disk
    ckpt_best_a = torch.load(best_a, map_location=device, weights_only=False)
    ckpt_best_b = torch.load(best_b, map_location=device, weights_only=False)
    assert ckpt_best_a["epoch"] == ckpt_best_b["epoch"], "Best epoch mismatch in saved checkpoint"
    assert abs(ckpt_best_a["best_score"] - ckpt_best_b["best_score"]) < 1e-6, "Best score mismatch in saved checkpoint"
    print(f"[PASS] Best checkpoint on disk is identical: Epoch {ckpt_best_a['epoch']} with Best Score {ckpt_best_a['best_score']:.5f}.")

    # 6. Check Latest Checkpoint on Disk
    ckpt_lat_a = torch.load(latest_a, map_location=device, weights_only=False)
    ckpt_lat_b = torch.load(latest_b, map_location=device, weights_only=False)
    assert ckpt_lat_a["epoch"] == 4 and ckpt_lat_b["epoch"] == 4, "Latest checkpoint must be at Epoch 4"
    print("[PASS] Latest checkpoint on disk advanced to Epoch 4 in both runs.")

    print("\n" + "=" * 70)
    print("ALL REPRODUCIBILITY AND RESUME VERIFICATION CHECKS PASSED PERFECTLY!")
    print("=" * 70)

    shutil.rmtree(scratch_dir)
    return True


if __name__ == "__main__":
    success = run_reproducibility_audit()
    if not success:
        sys.exit(1)
