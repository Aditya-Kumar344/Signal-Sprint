from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="DMC_Dataset/data.yaml",
    epochs=150,
    imgsz=640,
    batch=8,
    patience=30,
    lr0=0.001,
    lrf=0.01,
    warmup_epochs=5,
    optimizer="AdamW",
    mosaic=1.0,
    fliplr=0.5,
    flipud=0.2,
    hsv_s=0.7,
    hsv_v=0.4,
    scale=0.6,
    degrees=15.0,
    translate=0.1,
    mixup=0.15,
    copy_paste=0.1,
    device="cpu",
    name="dmc_v3",
    project="runs",
    save_period=10,
    val=True,
)
