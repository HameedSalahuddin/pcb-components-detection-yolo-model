from ultralytics import YOLO
model = YOLO("yolo26n.pt")
results = model.train(
    data="data/derived/detection_v1/data.yaml",
    epochs=100,
    imgsz=512,
    batch=1,
    device=0,
    workers=0,
    project="runs",
    name="yolo26n_debug",
    patience=25,
    plots=True,
    save=True,
    amp=False
)