from torch.utils.data import Dataset
from pathlib import Path
import config
from dataset_manager import get_files, make_sample


class InpaintingDataset(Dataset):
    def __init__(self,
                 image_root: str | Path | None = None,
                 mask_root: str | Path | None = None,
                 fixed_masks: bool = False) -> None:
        """
        fixed_masks = False  -> random masker (til train)
        fixed_masks = True   -> deterministiske masker (til val)
        """
        if image_root is None:
            image_root = config.IMAGE_FILE_PATH
        if mask_root is None:
            mask_root = config.MASK_FILE_PATH

        self.image_paths = get_files(image_root)
        self.mask_paths  = get_files(mask_root)
        self.fixed_masks = fixed_masks

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        sample = make_sample(
            self.image_paths,
            self.mask_paths,
            idx,
            use_fixed_mask=self.fixed_masks,
        )
        return sample
