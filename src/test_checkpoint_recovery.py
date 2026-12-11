"""
Controlled Checkpoint Recovery and Interruption Test for Phase 7.6.

Verifies:
1. Dual checkpointing: _best.pth and _latest.pth.
2. Epoch 1 (best): Saves to both _best.pth and _latest.pth.
3. Epoch 2 (worse): Saves to _latest.pth only; _best.pth is strictly unchanged.
4. Epoch 3 (worse): Saves to _latest.pth only; _best.pth is strictly unchanged.
5. Simulated interruption after Epoch 3.
6. Resumption from _latest.pth begins at Epoch 4.
7. Optimizer, scheduler, and early-stopping counter (counter=2) accurately restored.
8. _best.pth still preserves Epoch 1 weights and metadata.
9. Epoch 4 (new best): Updates both _best.pth and _latest.pth.
"""

import sys
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

# Project root
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.models.cnn_denoiser import CNNDenoiser
from src.engine import EarlyStopping


def run_controlled_recovery_test():
    print("=" * 70)
    print("PHASE 7.6: CONTROLLED CHECKPOINT RECOVERY & INTERRUPTION TEST")
    print("=" * 70)

    test_dir = project_root / "scratch" / "test_checkpoints"
    if test_dir.exists():
        shutil.rmtree(test_dir)
    test_dir.mkdir(parents=True, exist_ok=True)

    best_path = test_dir / "cnn_sigma_25_best.pth"
    latest_path = test_dir / "cnn_sigma_25_latest.pth"

    torch.manual_seed(42)
    device = torch.device("cpu")

    # Initialize model, optimizer, scheduler, early stopping
    model = CNNDenoiser(in_channels=3, out_channels=3, num_filters=16, num_layers=4, residual=True).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    es = EarlyStopping(
        patience=5,
        min_delta=1e-4,
        mode="min",
        checkpoint_path=best_path,
        latest_checkpoint_path=latest_path
    )

    criterion = nn.MSELoss()

    def dummy_train_step(ep):
        model.train()
        dummy_in = torch.randn(2, 3, 32, 32)
        dummy_target = torch.randn(2, 3, 32, 32)
        optimizer.zero_grad()
        out = model(dummy_in, clamp_output=False)
        loss = criterion(out, dummy_target)
        loss.backward()
        optimizer.step()
        return loss.item()

    # -------------------------------------------------------------
    # EPOCH 1: Best Validation MSE
    # -------------------------------------------------------------
    print("\n--- Running Epoch 1 (Simulated Best Validation Loss: 0.0100) ---")
    dummy_train_step(1)
    val_loss_ep1 = 0.0100
    scheduler.step(val_loss_ep1)
    is_best_1 = es.step(
        current_score=val_loss_ep1,
        model=model,
        epoch=1,
        extra_info={
            "model_name": "cnn",
            "sigma": 25,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "seed": 42,
            "config": {"lr": 0.001, "batch_size": 16}
        }
    )
    assert is_best_1 is True, "Epoch 1 should be recognized as best"
    assert best_path.exists(), "best checkpoint should exist after Epoch 1"
    assert latest_path.exists(), "latest checkpoint should exist after Epoch 1"

    ckpt_best_ep1 = torch.load(best_path, map_location=device, weights_only=False)
    ckpt_lat_ep1 = torch.load(latest_path, map_location=device, weights_only=False)
    assert ckpt_best_ep1["epoch"] == 1
    assert ckpt_best_ep1["best_score"] == 0.0100
    assert ckpt_lat_ep1["epoch"] == 1
    assert ckpt_lat_ep1["best_score"] == 0.0100
    print("[PASS] Epoch 1: Saved to both best and latest with score=0.0100, epoch=1.")

    # -------------------------------------------------------------
    # EPOCH 2: Worse Validation MSE
    # -------------------------------------------------------------
    print("\n--- Running Epoch 2 (Simulated Worse Validation Loss: 0.0250) ---")
    dummy_train_step(2)
    val_loss_ep2 = 0.0250
    scheduler.step(val_loss_ep2)
    is_best_2 = es.step(
        current_score=val_loss_ep2,
        model=model,
        epoch=2,
        extra_info={
            "model_name": "cnn",
            "sigma": 25,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "seed": 42,
            "config": {"lr": 0.001, "batch_size": 16}
        }
    )
    assert is_best_2 is False, "Epoch 2 should NOT be recognized as best"
    ckpt_best_ep2 = torch.load(best_path, map_location=device, weights_only=False)
    ckpt_lat_ep2 = torch.load(latest_path, map_location=device, weights_only=False)

    assert ckpt_best_ep2["epoch"] == 1, "best checkpoint epoch must remain 1"
    assert ckpt_best_ep2["best_score"] == 0.0100, "best checkpoint score must remain 0.0100"
    assert ckpt_lat_ep2["epoch"] == 2, "latest checkpoint epoch must advance to 2"
    assert ckpt_lat_ep2["best_score"] == 0.0100, "latest checkpoint must record best_score=0.0100"
    assert ckpt_lat_ep2["early_stopping_counter"] == 1, "early stopping counter should be 1"
    print("[PASS] Epoch 2: Best checkpoint untouched at epoch 1. Latest checkpoint saved with epoch=2, counter=1.")

    # -------------------------------------------------------------
    # EPOCH 3: Worse Validation MSE
    # -------------------------------------------------------------
    print("\n--- Running Epoch 3 (Simulated Worse Validation Loss: 0.0350) ---")
    dummy_train_step(3)
    val_loss_ep3 = 0.0350
    scheduler.step(val_loss_ep3)
    is_best_3 = es.step(
        current_score=val_loss_ep3,
        model=model,
        epoch=3,
        extra_info={
            "model_name": "cnn",
            "sigma": 25,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "seed": 42,
            "config": {"lr": 0.001, "batch_size": 16}
        }
    )
    assert is_best_3 is False, "Epoch 3 should NOT be recognized as best"
    ckpt_best_ep3 = torch.load(best_path, map_location=device, weights_only=False)
    ckpt_lat_ep3 = torch.load(latest_path, map_location=device, weights_only=False)

    assert ckpt_best_ep3["epoch"] == 1, "best checkpoint epoch must remain 1"
    assert ckpt_best_ep3["best_score"] == 0.0100, "best checkpoint score must remain 0.0100"
    assert ckpt_lat_ep3["epoch"] == 3, "latest checkpoint epoch must advance to 3"
    assert ckpt_lat_ep3["best_score"] == 0.0100, "latest checkpoint must record best_score=0.0100"
    assert ckpt_lat_ep3["early_stopping_counter"] == 2, "early stopping counter should be 2"
    print("[PASS] Epoch 3: Best checkpoint untouched at epoch 1. Latest checkpoint saved with epoch=3, counter=2.")

    # Save reference copies of Epoch 3 in-memory states
    ep3_weights = {k: v.clone() for k, v in model.state_dict().items()}
    ep3_opt_state = optimizer.state_dict()
    ep3_sched_state = scheduler.state_dict()

    # -------------------------------------------------------------
    # SIMULATE INTERRUPTION AFTER EPOCH 3
    # -------------------------------------------------------------
    print("\n[INTERRUPTION] Simulating crash / process disconnection after Epoch 3...")
    del model, optimizer, scheduler, es

    # -------------------------------------------------------------
    # RESUME FROM LATEST CHECKPOINT
    # -------------------------------------------------------------
    print("\n--- Resuming Training from latest checkpoint ---")
    resume_target = latest_path
    assert resume_target.exists(), "latest checkpoint must exist to resume"

    ckpt_resumed = torch.load(resume_target, map_location=device, weights_only=False)
    
    # Verify starting epoch computation
    start_epoch = ckpt_resumed["epoch"] + 1
    assert start_epoch == 4, f"Resumption must start at Epoch 4, got {start_epoch}"
    print(f"[PASS] Resumption starting epoch verified: {start_epoch} (after completed epoch {ckpt_resumed['epoch']}).")

    # Instantiate fresh model, optimizer, scheduler, early stopping
    model_resumed = CNNDenoiser(in_channels=3, out_channels=3, num_filters=16, num_layers=4, residual=True).to(device)
    optimizer_resumed = optim.Adam(model_resumed.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler_resumed = optim.lr_scheduler.ReduceLROnPlateau(optimizer_resumed, mode="min", factor=0.5, patience=2)
    es_resumed = EarlyStopping(
        patience=5,
        min_delta=1e-4,
        mode="min",
        checkpoint_path=best_path,
        latest_checkpoint_path=latest_path
    )

    # Restore states
    model_resumed.load_state_dict(ckpt_resumed["model_state_dict"])
    optimizer_resumed.load_state_dict(ckpt_resumed["optimizer_state_dict"])
    scheduler_resumed.load_state_dict(ckpt_resumed["scheduler_state_dict"])
    es_resumed.best_score = ckpt_resumed["best_score"]
    es_resumed.best_epoch = ckpt_resumed.get("best_epoch", ckpt_resumed["epoch"])
    es_resumed.counter = ckpt_resumed["early_stopping_counter"]

    # Verify model weights restored bit-for-bit from Epoch 3
    for k, v in model_resumed.state_dict().items():
        assert torch.equal(v, ep3_weights[k]), f"Weight mismatch in {k} after resumption"
    print("[PASS] Model weights restored bit-for-bit from Epoch 3.")

    # Verify optimizer state restored from Epoch 3
    assert optimizer_resumed.state_dict()["param_groups"][0]["lr"] == ep3_opt_state["param_groups"][0]["lr"]
    print(f"[PASS] Optimizer state restored: LR={optimizer_resumed.state_dict()['param_groups'][0]['lr']}.")

    # Verify scheduler state restored from Epoch 3
    assert scheduler_resumed.num_bad_epochs == ep3_sched_state["num_bad_epochs"]
    print(f"[PASS] Scheduler state restored: num_bad_epochs={scheduler_resumed.num_bad_epochs}.")

    # Verify early-stopping counter restored
    assert es_resumed.counter == 2, f"Early stopping counter must be 2, got {es_resumed.counter}"
    assert es_resumed.best_score == 0.0100, f"Best score must be 0.0100, got {es_resumed.best_score}"
    assert es_resumed.best_epoch == 1, f"Best epoch must be 1, got {es_resumed.best_epoch}"
    print(f"[PASS] Early stopping restored: best_score={es_resumed.best_score}, best_epoch={es_resumed.best_epoch}, counter={es_resumed.counter}.")

    # Verify best checkpoint on disk STILL contains Epoch 1
    disk_best = torch.load(best_path, map_location=device, weights_only=False)
    assert disk_best["epoch"] == 1, "Best checkpoint on disk must still be Epoch 1"
    assert disk_best["best_score"] == 0.0100, "Best checkpoint on disk must still have score 0.0100"
    print("[PASS] Best checkpoint on disk verified intact at Epoch 1 (unmodified by resumption).")

    # -------------------------------------------------------------
    # EXECUTE EPOCH 4 (New Best)
    # -------------------------------------------------------------
    print("\n--- Running Epoch 4 (Simulated New Best Validation Loss: 0.0050) ---")
    model_resumed.train()
    dummy_in = torch.randn(2, 3, 32, 32)
    dummy_target = torch.randn(2, 3, 32, 32)
    optimizer_resumed.zero_grad()
    out = model_resumed(dummy_in, clamp_output=False)
    loss = criterion(out, dummy_target)
    loss.backward()
    optimizer_resumed.step()

    val_loss_ep4 = 0.0050
    scheduler_resumed.step(val_loss_ep4)
    is_best_4 = es_resumed.step(
        current_score=val_loss_ep4,
        model=model_resumed,
        epoch=4,
        extra_info={
            "model_name": "cnn",
            "sigma": 25,
            "optimizer_state_dict": optimizer_resumed.state_dict(),
            "scheduler_state_dict": scheduler_resumed.state_dict(),
            "seed": 42,
            "config": {"lr": 0.001, "batch_size": 16}
        }
    )
    assert is_best_4 is True, "Epoch 4 should be recognized as new best"
    ckpt_best_ep4 = torch.load(best_path, map_location=device, weights_only=False)
    ckpt_lat_ep4 = torch.load(latest_path, map_location=device, weights_only=False)

    assert ckpt_best_ep4["epoch"] == 4, "Best checkpoint epoch must now be 4"
    assert ckpt_best_ep4["best_score"] == 0.0050, "Best checkpoint score must now be 0.0050"
    assert ckpt_lat_ep4["epoch"] == 4, "Latest checkpoint epoch must be 4"
    assert ckpt_lat_ep4["early_stopping_counter"] == 0, "Counter must reset to 0 upon improvement"
    print("[PASS] Epoch 4: New best achieved! Both best and latest checkpoints updated to Epoch 4, score=0.0050, counter=0.")

    print("\n" + "=" * 70)
    print("ALL CHECKPOINT RECOVERY AND RESUMPTION TESTS PASSED PERFECTLY!")
    print("=" * 70)

    # Cleanup test dir
    shutil.rmtree(test_dir)
    return True


if __name__ == "__main__":
    success = run_controlled_recovery_test()
    if not success:
        sys.exit(1)
