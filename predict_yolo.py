from ultralytics import YOLO

model = YOLO("runs/detect/runs_final/helmet_final/weights/best.pt")

model.predict(
    source="dataset/images/test",
    save=True,
    conf=0.25,
    project="runs_final",
    name="predictions_clean"
)

print("Done")