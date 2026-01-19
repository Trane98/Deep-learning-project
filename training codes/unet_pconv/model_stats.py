# model_stats.py

import torch
from thop import profile

from model_mobilenet_inpainting import MobileNetInpainting
from model_unet_inpainting import UNetInpainting
from model_pconv_unet_inpainting import PConvUNetInpainting


def count_params(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_stats(model, name: str, H: int, W: int):
    model.eval()
    device = torch.device("cpu")
    model.to(device)

    # Dummy input: batch=1, 4 kanaler (RGB + mask), HxW
    x = torch.randn(1, 4, H, W, device=device)

    # FLOPs (forward pass)
    with torch.no_grad():
        flops, _ = profile(model, inputs=(x,), verbose=False)

    total_params, trainable_params = count_params(model)

    print(f"\n=== {name} @ {H}x{W} ===")
    print(f"Total params:     {total_params:,}  (~{total_params/1e6:.3f} M)")
    print(f"Trainable params: {trainable_params:,}  (~{trainable_params/1e6:.3f} M)")
    print(f"FLOPs (forward):  {flops/1e6:.3f} MFLOPs  (~{flops/1e9:.3f} GFLOPs)")


def main():
    # MobileNet-inpainting
    mobilenet = MobileNetInpainting(in_channels=4)

    # UNet-inpainting
    unet = UNetInpainting(in_channels=4, base_channels=32)

    pconv_unet = PConvUNetInpainting(in_channels=4, base_channels=32)

    # De opløsninger du vil teste
    sizes = [(64, 64),(128,128), (256, 256)]

    for H, W in sizes:
        print_stats(mobilenet, "MobileNetInpainting", H, W)
        print_stats(unet, "UNetInpainting", H, W)
        print_stats(pconv_unet, "PConvUNetInpainting", H, W)


if __name__ == "__main__":
    main()

