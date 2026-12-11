# src/dataset.py
import os
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class TrafficSignDataset(Dataset):
    def __init__(self, img_dir, label_dir, transforms=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transforms = transforms
        self.imgs = sorted([
            f for f in os.listdir(img_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.label_dir, label_name)

        # Đọc ảnh và chuyển BGR -> RGB
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape

        boxes = []
        labels = []

        # Đọc nhãn chuẩn YOLO: class_id x_center y_center width height (đã chuẩn hóa 0-1)
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls_id, xc, yc, bw, bh = map(float, parts)
                        # Chuyển sang [x_min, y_min, x_max, y_max]
                        x_min = max(0.0, (xc - bw / 2) * w)
                        y_min = max(0.0, (yc - bh / 2) * h)
                        x_max = min(float(w), (xc + bw / 2) * w)
                        y_max = min(float(h), (yc + bh / 2) * h)

                        if x_max > x_min and y_max > y_min:
                            boxes.append([x_min, y_min, x_max, y_max])
                            # Lưu ý: Faster R-CNN quy định class 0 là Background (nền)
                            # Nên các class biển báo phải cộng thêm 1
                            labels.append(int(cls_id) + 1)

        if self.transforms:
            transformed = self.transforms(image=image, bboxes=boxes, labels=labels)
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]

        # Đưa ảnh về tensor float [0, 1] nếu chưa chuẩn hóa
        if not isinstance(image, torch.Tensor):
            image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        elif image.dtype == torch.uint8:
            image = image.float() / 255.0
        else:
            image = image.float() / 255.0 if image.max() > 1.0 else image.float()

        # Tạo dictionary target đúng chuẩn Torchvision Faster R-CNN
        target = {}
        if len(boxes) > 0:
            target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)
            target["labels"] = torch.as_tensor(labels, dtype=torch.int64)
        else:
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros((0,), dtype=torch.int64)
        
        target["image_id"] = torch.tensor([idx])
        return image, target

def get_train_transforms():
    return A.Compose([
        # Không dùng HorizontalFlip vì bộ nhãn có các biển rẽ trái/phải đối xứng (P-123a/b, W-201a/b, ...)
        A.RandomBrightnessContrast(p=0.3),
        A.MotionBlur(blur_limit=3, p=0.2),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

def get_val_transforms():
    return A.Compose([
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))