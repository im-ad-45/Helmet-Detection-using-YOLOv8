from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="dataset/data.yaml",
    epochs=10,
    imgsz=416,
    batch=4,
    project="runs_final",
    name="helmet_final"
)