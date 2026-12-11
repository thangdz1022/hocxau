# detect.py
import os
import cv2
import numpy as np
import torch
from src.model_rcnn import create_faster_rcnn_model
from src.sign_names import draw_detections_pil, format_sign_label, load_classes

# Danh sách mặc định nếu chưa có data/classes.txt (index 0 là Background)
DEFAULT_CLASSES = [
    "__background__", "Cam di nguoc chieu", "Cam dung va do",
    "Cam re trai", "Gioi han toc do 50", "Nguy hiem"
]

CLASSES = load_classes("data/classes.txt", DEFAULT_CLASSES)

def detect_image(image_path, weights_path, threshold=0.6):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh đầu vào: {image_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {weights_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_faster_rcnn_model(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()

    orig_img = cv2.imread(image_path)
    if orig_img is None:
        raise ValueError(f"Không thể đọc ảnh: {image_path}")
    rgb_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0

    with torch.no_grad():
        prediction = model([img_tensor.to(device)])[0]

    boxes = prediction["boxes"].cpu().numpy()
    labels = prediction["labels"].cpu().numpy()
    scores = prediction["scores"].cpu().numpy()

    h, w, _ = rgb_img.shape
    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if score >= threshold:
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            raw_code = CLASSES[label] if label < len(CLASSES) else f"ID_{label}"
            class_name = format_sign_label(raw_code)
            detections.append({
                "box": (x1, y1, x2, y2),
                "label_id": int(label),
                "class_name": class_name,
                "score": float(score),
            })
            print(f"- {class_name} ({score:.2%}) tại {x1, y1, x2, y2}")

    result_rgb = draw_detections_pil(rgb_img, detections)
    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite("result.jpg", result_bgr)
    print("Đã lưu kết quả tại result.jpg")

if __name__ == "__main__":
    detect_image("test.jpg", "checkpoints/best_faster_rcnn.pth", threshold=0.6)