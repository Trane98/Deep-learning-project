from pathlib import Path


def select_model():
    """
    Choose inpainting model based on number:
      1-3  is MobileNetInpainting
      4-6  is UNetInpainting
      7-9  is PConvUNetInpainting

    Returns:
      (model_weights_path: Path, model_type: str, fp_bits: int)
      where model_type is one of: "mobilenet", "unet", "pconv"
      and fp_bits is 16 or 32.
    """
    entries = {
        1: ("mobilenet64_med_punish.pth", "mobilenet"),
        2: ("mobilenet128_med_punish.pth", "mobilenet"),
        3: ("mobilenet256_med_punish.pth", "mobilenet"),
        4: ("unet64.pth", "unet"),
        5: ("unet128.pth", "unet"),
        6: ("unet256.pth", "unet"),
        7: ("pconv_unet_lite64_first_trainig_run.pth",  "pconv"),
        8: ("pconv_unet_lite128_first_trainig_run.pth", "pconv"),
        9: ("pconv_unet_lite256_first_trainig_run.pth", "pconv"),
    }

    print("Select a model:")
    for i, (name, mtype) in entries.items():
        print(f"{i}: {name}  [{mtype}]")

    choice = int(input("Enter number (1-12): "))

    filename, model_type = entries[choice]
    modeller_path = Path(__file__).parent / "modeller"
    weights_path = (modeller_path / filename).resolve()

    # ---- Pick FP16 / FP32 ----
    print("\nSelect precision:")
    print("1: FP32")
    print("2: FP16")
    prec_choice = int(input("Enter number (1-2): "))

    if prec_choice == 1:
        fp_bits = 32
    else:
        fp_bits = 16

    return weights_path, model_type, fp_bits


def find_u2net_model():
    base = Path(__file__).parent
    return (base / "modeller" / "u2net_human_seg.pth").resolve()