from pathlib import Path

# Nye mapper
TRAIN_IMAGE_FILE_PATH = Path("/ceph/project/p3g3/data/images_train")
VAL_IMAGE_FILE_PATH   = Path("/ceph/project/p3g3/data/images_val")
MASK_FILE_PATH        = Path("/ceph/project/p3g3/data/masks")

# Bevar denne som alias til train (så gammel kode stadig virker)
IMAGE_FILE_PATH = TRAIN_IMAGE_FILE_PATH

IMAGE_SIZE  = (256, 256)   # eller 128/256 afhængigt af modellen
BATCH_SIZE  = 128
NUM_WORKERS = 7
BACKGROUND_LOSS_WEIGHT = 0.4
TV_LOSS_WEIGHT = 0.01
WEIGHT_DECAY = 1e-4