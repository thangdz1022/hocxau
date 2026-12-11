# train_rcnn.py
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src.dataset import TrafficSignDataset, get_train_transforms, get_val_transforms
from src.model_rcnn import create_faster_rcnn_model


def collate_fn(batch):
    return tuple(zip(*batch))


def train_one_epoch(model, optimizer, data_loader, device, scaler=None):
    model.train()
    total_loss = 0.0
    use_amp = scaler is not None and device.type == "cuda"

    for images, targets in tqdm(data_loader, desc="Training"):
        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        if use_amp:
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            optimizer.step()

        total_loss += losses.item()
    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    metric = MeanAveragePrecision()
    use_amp = device.type == "cuda"

    for images, targets in tqdm(data_loader, desc="Evaluating"):
        images = [img.to(device, non_blocking=True) for img in images]
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)

        preds = [{k: v.cpu() for k, v in out.items()} for out in outputs]
        tgts = [{k: v.cpu() for k, v in t.items()} for t in targets]
        metric.update(preds, tgts)

    results = metric.compute()
    return results["map_50"].item(), results["map"].item()


def get_num_classes(classes_file="data/classes.txt", default_fg_classes=56):
    if os.path.exists(classes_file):
        with open(classes_file, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        if names:
            return len(names) + 1
    return default_fg_classes + 1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Cấu hình (Tự động đọc số lớp từ data/classes.txt, mặc định 56 lớp + 1 background = 57)
    NUM_CLASSES = get_num_classes("data/classes.txt", default_fg_classes=56)
    print(f"Number of classes (including background): {NUM_CLASSES}")
    BATCH_SIZE = 2  # ~1.76 GB VRAM với FP16 + 640px, an toàn cho GPU 4GB VRAM
    NUM_EPOCHS = 20
    LR = 0.005
    PATIENCE = 5       # Dừng sớm nếu mAP@0.5 không tăng thêm sau 5 epoch liên tiếp
    MIN_DELTA = 0.001  # Mức tăng tối thiểu để tính là có cải thiện

    train_dataset = TrafficSignDataset("data/train/images", "data/train/labels", get_train_transforms())
    val_dataset = TrafficSignDataset("data/val/images", "data/val/labels", get_val_transforms())

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "collate_fn": collate_fn,
        "num_workers": 2,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": True,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    os.makedirs("checkpoints", exist_ok=True)
    last_ckpt_path = "checkpoints/last_checkpoint.pth"
    best_weights_path = "checkpoints/best_faster_rcnn.pth"

    has_resume = os.path.exists(last_ckpt_path) or os.path.exists(best_weights_path)
    model = create_faster_rcnn_model(num_classes=NUM_CLASSES, pretrained=not has_resume).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    start_epoch = 1
    best_map = 0.0
    no_improve_epochs = 0

    if os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_map = ckpt.get("best_map", 0.0)
        no_improve_epochs = ckpt.get("no_improve_epochs", 0)
        print(f"--> Tiếp tục train từ epoch {start_epoch} (best mAP@0.5 = {best_map:.4f})")
    elif os.path.exists(best_weights_path):
        model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
        print("--> Đang đo lại mAP@0.5 của checkpoints/best_faster_rcnn.pth hiện có...")
        best_map, best_map_95 = evaluate(model, val_loader, device)
        print(f"--> Đã nạp trọng số cũ (mAP@0.5 = {best_map:.4f} | mAP@0.5:0.95 = {best_map_95:.4f}), tiếp tục train!")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} ---")
        train_loss = train_one_epoch(model, optimizer, train_loader, device, scaler=scaler)
        lr_scheduler.step()

        map_50, map_50_95 = evaluate(model, val_loader, device)
        print(f"Loss: {train_loss:.4f} | mAP@0.5: {map_50:.4f} | mAP@0.5:0.95: {map_50_95:.4f}")

        if map_50 > best_map + MIN_DELTA:
            best_map = map_50
            no_improve_epochs = 0
            torch.save(model.state_dict(), best_weights_path)
            print(f"--> Đã lưu model tốt nhất (mAP@0.5 = {best_map:.4f})")
        else:
            no_improve_epochs += 1
            print(f"--> mAP@0.5 không cải thiện ({no_improve_epochs}/{PATIENCE} epoch)")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_map": best_map,
            "no_improve_epochs": no_improve_epochs,
        }, last_ckpt_path)

        if no_improve_epochs >= PATIENCE:
            print(f"\n[Early Stopping] Dừng huấn luyện tại epoch {epoch} vì mAP@0.5 không tăng thêm sau {PATIENCE} epoch.")
            break


if __name__ == "__main__":
    main()
