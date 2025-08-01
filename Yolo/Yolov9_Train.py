from ultralytics import YOLO


if __name__ == '__main__':
    # Use the model
    model = YOLO("yolo11x-seg.pt")
    results = model.train(data='f.yaml', epochs=500, imgsz=1024, batch=2, device=0, amp=True) #optimizer='SGD')
    results = model.val()  # evaluate model performance on the validation set
