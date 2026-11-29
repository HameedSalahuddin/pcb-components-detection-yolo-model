from ultralytics import YOLO


def main() -> None:
    """Train YOLO26 Nano conservatively on the derived detection_v1 dataset."""
    model = YOLO("yolo26n.pt")
    results = model.train(
        data="data/derived/detection_v1/data.yaml",
        epochs=100,
        imgsz=512,
        batch=1,
        device=0,
        workers=0,
        project="runs/detect",
        name="yolo26n_detection_v1",
        exist_ok=False,
        patience=25,
        plots=True,
        save=True,
        amp=False,
    )
    print("Training complete. Save dir:", results.save_dir)


if __name__ == "__main__":
    main()
