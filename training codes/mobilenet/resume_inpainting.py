# resume_inpainting.py

import os
import torch
from torch.utils.data import DataLoader
import torch.optim as optim

from dataloader_mobilenetv2 import InpaintingDataset
from model_mobilenet_inpainting import MobileNetInpainting
import config


# ========= masked L1 loss =========

def masked_l1_loss(pred: torch.Tensor,
                   target: torch.Tensor,
                   mask: torch.Tensor) -> torch.Tensor:
    """
    pred, target: (B, 3, H, W)
    mask: (B, 1, H, W) med 1 = område der skal inpaintes
    """
    mask_3 = mask.expand_as(pred)
    inv_mask_3 = 1.0 - mask_3

    diff = (pred - target).abs()

    # ===== Foreground (inpainting-område) =====
    fg_diff = diff * mask_3
    num_fg = mask_3.sum()

    if num_fg > 0:
        fg_loss = fg_diff.sum() / num_fg
    else:
        fg_loss = torch.zeros((), device=pred.device)

    # ===== Background (udenfor masken) =====
    bg_diff = diff * inv_mask_3
    num_bg = inv_mask_3.sum()

    if num_bg > 0:
        bg_loss = bg_diff.sum() / num_bg
    else:
        bg_loss = torch.zeros((), device=pred.device)

    # ===== TV-loss inde i masken (glatter udfyldningen) =====
    # vertikal forskel
    dy = (pred[:, :, 1:, :] - pred[:, :, :-1, :])
    mask_y = mask_3[:, :, 1:, :] * mask_3[:, :, :-1, :]

    # horisontal forskel
    dx = (pred[:, :, :, 1:] - pred[:, :, :, :-1])
    mask_x = mask_3[:, :, :, 1:] * mask_3[:, :, :, :-1]

    tv_num = (dy.abs() * mask_y).sum() + (dx.abs() * mask_x).sum()
    tv_den = mask_y.sum() + mask_x.sum()
    if tv_den > 0:
        tv_loss = tv_num / tv_den
    else:
        tv_loss = torch.zeros((), device=pred.device)

    # ===== Kombineret loss =====
    loss = (
        fg_loss
        + config.BACKGROUND_LOSS_WEIGHT * bg_loss
        + config.TV_LOSS_WEIGHT * tv_loss
    )
    return loss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, flush=True)

    CHECKPOINT_PATH = "mobilenet_inpaint_checkpoint.pth"
    BEST_MODEL_PATH = "mobilenet_inpaint_best_val.pth"

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"[RESUME] No checkpoint found at {CHECKPOINT_PATH}. Nothing to resume.")
        return

    # --- Datasets (samme som i train) ---
    train_ds = InpaintingDataset(
        image_root=config.TRAIN_IMAGE_FILE_PATH,
        mask_root=config.MASK_FILE_PATH,
    )
    val_ds = InpaintingDataset(
        image_root=config.VAL_IMAGE_FILE_PATH,
        mask_root=config.MASK_FILE_PATH,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    train_size = len(train_ds)
    val_size = len(val_ds)

    print(f"[RESUME] Train size: {train_size}", flush=True)
    print(f"[RESUME] Val   size: {val_size}", flush=True)

    # --- Model + optimizer ---
    model = MobileNetInpainting(in_channels=4).to(device)

    # weight_decay sættes bare til noget midlertidigt her – vi overskriver efter load
    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.0,
    )

    # --- Load checkpoint ---
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint.get("epoch", 0)
    best_val_loss = checkpoint.get("best_val_loss", float("inf"))

    # ⬇️ HER sørger vi for finetuning-lr OG bruger config.WEIGHT_DECAY
    for g in optimizer.param_groups:
        g["lr"] = 1e-5                 # lavere lr til finetuning
        g["weight_decay"] = config.WEIGHT_DECAY

    print(f"[RESUME] Resuming from epoch {start_epoch}", flush=True)
    print(f"[RESUME] Best val loss so far: {best_val_loss:.4f}", flush=True)

    EXTRA_EPOCHS = 10
    end_epoch = start_epoch + EXTRA_EPOCHS

    for epoch in range(start_epoch, end_epoch):
        print(f"\n[RESUME] --- Epoch {epoch+1} ---", flush=True)

        # ===== TRAIN =====
        model.train()
        train_running = 0.0

        for batch in train_loader:
            inputs = batch["input"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = masked_l1_loss(outputs, targets, mask)
            loss.backward()
            optimizer.step()

            train_running += loss.item() * inputs.size(0)

        train_loss = train_running / train_size

        # ===== VAL =====
        model.eval()
        val_running = 0.0

        with torch.no_grad():
            for batch in val_loader:
                inputs = batch["input"].to(device, non_blocking=True)
                targets = batch["target"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)

                outputs = model(inputs)
                loss = masked_l1_loss(outputs, targets, mask)
                val_running += loss.item() * inputs.size(0)

        val_loss = val_running / val_size

        print(
            f"[RESUME] Epoch {epoch+1} - "
            f"train_loss: {train_loss:.4f} - "
            f"val_loss: {val_loss:.4f} - "
            f"best_val: {best_val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            old_best = best_val_loss
            best_val_loss = val_loss

            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(
                f"[RESUME] *** New BEST val model saved to {BEST_MODEL_PATH} "
                f"(prev {old_best:.4f} -> {best_val_loss:.4f})",
                flush=True,
            )

        new_checkpoint = {
            "epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
        }
        torch.save(new_checkpoint, CHECKPOINT_PATH)
        print(f"[RESUME] Checkpoint updated at {CHECKPOINT_PATH}", flush=True)

    print("[RESUME] Finished extra training.", flush=True)


if __name__ == "__main__":
    main()
