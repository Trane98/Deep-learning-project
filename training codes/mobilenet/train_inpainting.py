# train_inpainting.py

import time
import torch
from torch.utils.data import DataLoader
import torch.optim as optim

from dataloader_mobilenetv2 import InpaintingDataset
from model_mobilenet_inpainting import MobileNetInpainting
import config


# ==========================
# Masked L1 loss
# ==========================

def masked_l1_loss(pred: torch.Tensor,
                   target: torch.Tensor,
                   mask: torch.Tensor) -> torch.Tensor:
    """
    pred, target: (B, 3, H, W)
    mask: (B, 1, H, W) med 1 = område der skal inpaintes

    Vi gør nu to ting:
    - kraftig loss på området med mask == 1 (inpainting)
    - svagere loss på området med mask == 0 (bevar original baggrund)
    """
    # Udvid masken til 3 kanaler
    mask_3 = mask.expand_as(pred)          # (B, 3, H, W)
    inv_mask_3 = 1.0 - mask_3              # 1 = baggrund, 0 = hul

    diff = (pred - target).abs()           # (B, 3, H, W)

    # Foreground (inpainting-område)
    fg_diff = diff * mask_3
    num_fg = mask_3.sum()

    if num_fg > 0:
        fg_loss = fg_diff.sum() / num_fg
    else:
        fg_loss = torch.zeros((), device=pred.device)

    # Background (udenfor masken)
    bg_diff = diff * inv_mask_3
    num_bg = inv_mask_3.sum()

    if num_bg > 0:
        bg_loss = bg_diff.sum() / num_bg
    else:
        bg_loss = torch.zeros((), device=pred.device)

    # Kombineret loss:
    # - foreground vægtes 1.0
    # - background vægtes lavere (fx 0.1) fra config
    loss = fg_loss + config.BACKGROUND_LOSS_WEIGHT * bg_loss
    return loss




# ==========================
# Main training
# ==========================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, flush=True)

    # ========== Datasets ==========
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

    print(f"Train size: {train_size} samples", flush=True)
    print(f"Val   size: {val_size} samples", flush=True)
    print(f"Batch size: {config.BATCH_SIZE}, workers: {config.NUM_WORKERS}", flush=True)
    print(f"Train batches per epoch: {len(train_loader)}", flush=True)
    print(f"Val   batches per epoch: {len(val_loader)}", flush=True)

    # (valgfrit) lille profil på de første 20 batches
    print("Profiling first 20 train batches...", flush=True)
    t0 = time.time()
    for i, batch in enumerate(train_loader):
        if i == 20:
            break
    t1 = time.time()
    print(f"Time for 20 batches: {t1 - t0:.2f} sec", flush=True)
    print(f"Time per batch: {(t1 - t0) / 20:.4f} sec", flush=True)

    # ========== Model & optimizer ==========
    model = MobileNetInpainting(in_channels=4).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    num_epochs = 10  # antal epochs i DENNE træningskørsel
    best_val_loss = float("inf")

    BEST_MODEL_PATH = "mobilenet_inpaint_best_val.pth"
    FINAL_MODEL_PATH = "mobilenet_inpaint_final.pth"
    CHECKPOINT_PATH = "mobilenet_inpaint_checkpoint.pth"

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---", flush=True)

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

        # ===== VALIDATION =====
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

        # ===== LOG =====
        print(
            f"Epoch {epoch + 1}/{num_epochs} "
            f"- train_loss: {train_loss:.4f} "
            f"- val_loss: {val_loss:.4f} "
            f"- best_val: {best_val_loss:.4f}",
            flush=True,
        )

        # ===== BEST MODEL (på val) =====
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(
                f"*** New BEST val model saved to {BEST_MODEL_PATH} "
                f"(best_val_loss = {best_val_loss:.4f})",
                flush=True,
            )

        # ===== CHECKPOINT =====
        checkpoint = {
            "epoch": epoch + 1,               # næste epoch vi skal starte på
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
        }
        torch.save(checkpoint, CHECKPOINT_PATH)
        print(f"Checkpoint saved to {CHECKPOINT_PATH}", flush=True)

    # ===== FINAL MODEL (sidste epoch, ikke nødvendigvis bedst) =====
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    print(f"Final model saved to {FINAL_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    main()
