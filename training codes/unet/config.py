from pathlib import Path

# Nye mapper
TRAIN_IMAGE_FILE_PATH = Path("/ceph/project/p3g3/data/images_train")
VAL_IMAGE_FILE_PATH   = Path("/ceph/project/p3g3/data/images_val")
MASK_FILE_PATH        = Path("/ceph/project/p3g3/data/masks")

# Bevar denne som alias til train (så gammel kode stadig virker)
IMAGE_FILE_PATH = TRAIN_IMAGE_FILE_PATH

# Vælg opløsning pr. eksperiment:
# (64, 64), (128, 128) eller (256, 256)
IMAGE_SIZE  = (256, 256)

BATCH_SIZE  = 96
NUM_WORKERS = 7

# NYT: vælg model
# "mobilenet" eller "unet"
MODEL_NAME = "unet"

# Hvor hårdt vi straffer ændringer udenfor masken
BACKGROUND_LOSS_WEIGHT = 0.2   # lidt højere end 0.1 til finetuning

# Lidt glatning inde i masken (Total Variation loss)
TV_LOSS_WEIGHT = 0.01          # lille startværdi

# Regularisering på vægtene i AdamW
WEIGHT_DECAY = 1e-4            # klassisk startværdi