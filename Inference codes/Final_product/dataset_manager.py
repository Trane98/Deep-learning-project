from PIL import Image
import torch
import torchvision.transforms as T
from typing import Tuple

def preprocess_image(img: Image.Image, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    PIL RGB -> tensor in the form (3, H, W), values in [0, 1].
    image_size: (H, W), e.g. (64, 64), (128, 128) or (256, 256)
    """
    transform = T.Compose([
        T.Resize(image_size),
        T.ToTensor(),  # (C,H,W) with values [0,1]
    ])
    return transform(img)


def preprocess_mask(mask_img: Image.Image, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    PIL mask -> tensor in the form (1, H, W), values in {0.0, 1.0}.
    We assume that mask = 1 where there is a hole/person.
    """
    mask_img = mask_img.convert("L")

    transform = T.Compose([
        T.Resize(image_size),
        T.ToTensor(),  # (1,H,W) with values [0,1]
    ])

    mask_tensor = transform(mask_img)
    mask_tensor = (mask_tensor > 0.5).float()  # binary mask
    return mask_tensor


def make_masked_image(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    image: (3, H, W), mask: (1, H, W) with 1 in the holes.
    We set the holes to 0 (black), the rest is kept.
    """
    return image * (1.0 - mask)


def build_model_input(masked_image: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
    """
    masked_image: (3, H, W)
    mask:        (1, H, W)
    return:      (4, H, W) = concat(image, mask)
    """
    return torch.cat([masked_image, mask], dim=0)
