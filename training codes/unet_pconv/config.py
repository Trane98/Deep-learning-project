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
MODEL_NAME = "pconv_unet"

# NYT: hvor meget vi straffer ændringer udenfor masken
BACKGROUND_LOSS_WEIGHT = 0.1

WEIGHT_DECAY = 1e-4 # Senere 1e-4

LR = 1e-5