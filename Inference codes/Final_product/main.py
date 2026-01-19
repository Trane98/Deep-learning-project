import cv2
import torch
import time


import select_model
import realtime_inpainting


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("➡ Device:", device)

    # Choose models + FP
    u2net_weights = select_model.find_u2net_model()
    inpaint_weights, inpaint_type, fp_bits = select_model.select_model()
    use_fp16 = (fp_bits == 16 and device.type == "cuda")
    print(f"Precision: FP{fp_bits} (FP16 aktiv: {use_fp16})")

    # Choose image size
    image_size = realtime_inpainting.choose_image_size()
    print("Using image size:", image_size)

    # Load models
    net_seg, net_inpaint = realtime_inpainting.load_models(
        device,
        u2net_weights,
        inpaint_weights,
        inpaint_type,
        use_fp16=use_fp16,
    )

    # Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam!")
        return

    print("Realtime pipeline running. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result_frame = realtime_inpainting.run_pipeline(
            frame,
            net_seg,
            net_inpaint,
            device,
            image_size,
            use_fp16=use_fp16,
        )


        display = cv2.resize(result_frame, (512, 512), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Realtime Inpainting", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
