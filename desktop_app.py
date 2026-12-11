# desktop_app.py
import os
import time
import threading
import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageFont, ImageTk

from src.model_rcnn import create_faster_rcnn_model
from src.sign_names import draw_detections_pil, format_sign_label, get_unicode_font, load_classes as load_classes_shared

# ==========================================
# CẤU HÌNH NHÃN & MÀU SẮC
# ==========================================
DEFAULT_CLASSES = [
    "__background__", "Cam di nguoc chieu", "Cam dung va do",
    "Cam re trai", "Gioi han toc do 50", "Nguy hiem"
]

PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255)
]

def load_classes(file_path="data/classes.txt"):
    return load_classes_shared(file_path, DEFAULT_CLASSES)

def get_font(size=16):
    return get_unicode_font(size)

# ==========================================
# ỨNG DỤNG DESKTOP TKINTER
# ==========================================
class TrafficSignDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Nhận dạng Biển báo Giao thông - Faster R-CNN (PyTorch)")
        self.root.geometry("1280x760")
        self.root.minsize(1050, 650)

        # Biến trạng thái
        self.classes = load_classes("data/classes.txt")
        self.weights_path = tk.StringVar(value="checkpoints/best_faster_rcnn.pth")
        self.conf_threshold = tk.DoubleVar(value=0.60)
        self.skip_frames = tk.IntVar(value=2)
        self.save_video_var = tk.BooleanVar(value=True)

        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_running = False
        self.cap = None
        self.current_result_rgb = None
        self.current_photo = None
        self.crop_photos = []  # Giữ tham chiếu ảnh crop không bị GC xóa
        self.last_image_state = None  # Lưu kết quả thô của ảnh hiện tại để lọc lại khi kéo thanh ngưỡng

        self._build_ui()
        self._load_model_async()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # ------------------------------------------
    # XÂY DỰNG GIAO DIỆN
    # ------------------------------------------
    def _build_ui(self):
        # Chia 3 cột: Trái (Điều khiển) | Giữa (Hiển thị ảnh/video) | Phải (Kết quả chi tiết)
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # === CỘT TRÁI: BẢNG ĐIỀU KHIỂN ===
        left_frame = ttk.LabelFrame(main_pane, text="⚙️ Bảng điều khiển", width=270, padding=10)
        main_pane.add(left_frame, weight=0)

        # Thông tin thiết bị & model
        dev_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        ttk.Label(left_frame, text=f"Thiết bị: {dev_name}", font=("Arial", 9, "bold")).pack(anchor="w", pady=(0, 4))
        self.lbl_model_status = ttk.Label(left_frame, text="Đang tải mô hình...", foreground="blue", wraplength=240)
        self.lbl_model_status.pack(anchor="w", pady=(0, 8))

        # Chọn file weights
        ttk.Label(left_frame, text="File trọng số (.pth):").pack(anchor="w")
        weight_row = ttk.Frame(left_frame)
        weight_row.pack(fill=tk.X, pady=(2, 8))
        ttk.Entry(weight_row, textvariable=self.weights_path).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(weight_row, text="...", width=3, command=self.browse_weights).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(left_frame, text="🔄 Tải lại mô hình", command=self._load_model_async).pack(fill=tk.X, pady=(0, 12))

        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # Ngưỡng tin cậy
        self.lbl_conf = ttk.Label(left_frame, text=f"Ngưỡng tin cậy: {self.conf_threshold.get():.2f}")
        self.lbl_conf.pack(anchor="w")
        ttk.Scale(
            left_frame, from_=0.10, to=0.95, variable=self.conf_threshold,
            command=self._on_conf_change
        ).pack(fill=tk.X, pady=(2, 10))

        # Skip frames cho video
        skip_row = ttk.Frame(left_frame)
        skip_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(skip_row, text="Bước nhảy Frame (Video):").pack(side=tk.LEFT)
        ttk.Spinbox(skip_row, from_=1, to=10, textvariable=self.skip_frames, width=5).pack(side=tk.RIGHT)

        ttk.Checkbutton(
            left_frame, text="Tự động lưu video kết quả (.mp4)", variable=self.save_video_var
        ).pack(anchor="w", pady=(0, 10))

        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # Các nút chức năng chính
        ttk.Button(left_frame, text="🖼️ Chọn Ảnh để nhận dạng", command=self.open_image).pack(fill=tk.X, pady=4, ipady=4)
        ttk.Button(left_frame, text="🎥 Chọn Video để nhận dạng", command=self.open_video).pack(fill=tk.X, pady=4, ipady=4)
        ttk.Button(left_frame, text="📷 Mở Webcam thời gian thực", command=self.open_webcam).pack(fill=tk.X, pady=4, ipady=4)
        self.btn_stop = ttk.Button(left_frame, text="⏹️ Dừng Video / Webcam", command=self.stop_stream, state=tk.DISABLED)
        self.btn_stop.pack(fill=tk.X, pady=4, ipady=4)

        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        self.btn_save_img = ttk.Button(left_frame, text="💾 Lưu Ảnh kết quả", command=self.save_current_image, state=tk.DISABLED)
        self.btn_save_img.pack(fill=tk.X, pady=4, ipady=3)

        # === CỘT GIỮA: KHUNG HIỂN THỊ ===
        center_frame = ttk.LabelFrame(main_pane, text="📺 Khung hiển thị kết quả", padding=6)
        main_pane.add(center_frame, weight=3)

        self.canvas = tk.Canvas(center_frame, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas_text = self.canvas.create_text(
            300, 250, text="Chọn Ảnh, Video hoặc Webcam ở cột bên trái để bắt đầu",
            fill="#aaaaaa", font=("Arial", 13), justify=tk.CENTER, anchor=tk.CENTER
        )
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self.lbl_status_bar = ttk.Label(center_frame, text="Sẵn sàng.", relief=tk.SUNKEN, anchor="w", padding=(6, 3))
        self.lbl_status_bar.pack(fill=tk.X, pady=(6, 0))

        # === CỘT PHẢI: THỐNG KÊ & BẢNG CHI TIẾT ===
        right_frame = ttk.LabelFrame(main_pane, text="📊 Chi tiết nhận dạng", width=330, padding=8)
        main_pane.add(right_frame, weight=1)

        self.lbl_metrics = ttk.Label(
            right_frame, text="Số biển báo: 0  |  Thời gian: 0 ms", font=("Arial", 10, "bold")
        )
        self.lbl_metrics.pack(anchor="w", pady=(0, 8))

        # Bảng danh sách biển báo
        cols = ("stt", "name", "conf")
        self.tree = ttk.Treeview(right_frame, columns=cols, show="headings", height=12)
        self.tree.heading("stt", text="#")
        self.tree.heading("name", text="Loại biển báo")
        self.tree.heading("conf", text="Độ tin cậy")
        self.tree.column("stt", width=35, anchor="center")
        self.tree.column("name", width=220, anchor="w")
        self.tree.column("conf", width=75, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        # Khung hiển thị ảnh cắt (Crop)
        ttk.Label(right_frame, text="Ảnh cắt từng biển báo (Top 6):", font=("Arial", 9, "bold")).pack(anchor="w", pady=(4, 4))
        self.crop_container = ttk.Frame(right_frame)
        self.crop_container.pack(fill=tk.X)

    # ------------------------------------------
    # TẢI MÔ HÌNH
    # ------------------------------------------
    def browse_weights(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch Weights", "*.pth"), ("All Files", "*.*")])
        if path:
            self.weights_path.set(path)
            self._load_model_async()

    def _load_model_async(self):
        self.lbl_model_status.config(text="Đang tải mô hình...", foreground="blue")
        threading.Thread(target=self._load_model_worker, daemon=True).start()

    def _load_model_worker(self):
        w_path = self.weights_path.get()
        num_classes = len(self.classes)
        try:
            if os.path.exists(w_path):
                model = create_faster_rcnn_model(num_classes=num_classes, pretrained=False)
                model.load_state_dict(torch.load(w_path, map_location=self.device))
                msg = f"✅ Đã tải model ({num_classes - 1} lớp)"
                color = "green"
            else:
                model = create_faster_rcnn_model(num_classes=num_classes, pretrained=True)
                msg = f"⚠️ Không thấy file .pth (đang dùng pretrained mặc định)"
                color = "#cc6600"

            model.to(self.device).eval()
            self.model = model
            self.root.after(0, lambda: self.lbl_model_status.config(text=msg, foreground=color))
        except Exception as e:
            self.root.after(0, lambda: self.lbl_model_status.config(text=f"❌ Lỗi tải model: {e}", foreground="red"))

    # ------------------------------------------
    # SUY LUẬN & VẼ BOUNDING BOX
    # ------------------------------------------
    def _infer_raw(self, rgb_img):
        if self.model is None:
            return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,), dtype=float), 0.0

        img_tensor = torch.tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model([img_tensor.to(self.device)])[0]
        infer_ms = (time.perf_counter() - t0) * 1000

        return (
            outputs["boxes"].cpu().numpy(),
            outputs["labels"].cpu().numpy(),
            outputs["scores"].cpu().numpy(),
            infer_ms,
        )

    def _filter_detections(self, rgb_img, boxes, labels, scores, thresh):
        h, w, _ = rgb_img.shape
        detections = []
        for box, label, score in zip(boxes, labels, scores):
            if score >= thresh:
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    raw_code = self.classes[label] if label < len(self.classes) else f"ID_{label}"
                    cls_name = format_sign_label(raw_code)
                    detections.append({
                        "box": (x1, y1, x2, y2),
                        "label_id": int(label),
                        "class_name": cls_name,
                        "score": float(score)
                    })
        return detections

    def predict_frame(self, rgb_img):
        boxes, labels, scores, infer_ms = self._infer_raw(rgb_img)
        detections = self._filter_detections(rgb_img, boxes, labels, scores, self.conf_threshold.get())
        return detections, infer_ms

    def _on_conf_change(self, val):
        self.lbl_conf.config(text=f"Ngưỡng tin cậy: {float(val):.2f}")
        if not self.is_running and self.last_image_state is not None:
            self._refresh_last_image()

    def _refresh_last_image(self):
        rgb, boxes, labels, scores, infer_ms, filename = self.last_image_state
        thresh = self.conf_threshold.get()
        detections = self._filter_detections(rgb, boxes, labels, scores, thresh)
        annotated = self.draw_boxes(rgb, detections)
        self.update_display(
            annotated, rgb, detections, infer_ms,
            f"Đã cập nhật ảnh: {filename} (ngưỡng {thresh:.2f})"
        )
        self.btn_save_img.config(state=tk.NORMAL)

    def draw_boxes(self, rgb_img, detections):
        return draw_detections_pil(rgb_img, detections, palette=PALETTE)

    def _on_canvas_resize(self, event):
        if self.canvas_text is not None and self.current_result_rgb is None:
            self.canvas.coords(self.canvas_text, event.width // 2, event.height // 2)
            self.canvas.itemconfigure(self.canvas_text, width=max(200, event.width - 40))

    # ------------------------------------------
    # CẬP NHẬT GIAO DIỆN HIỂN THỊ
    # ------------------------------------------
    def update_display(self, rgb_annotated, raw_rgb, detections, infer_ms, status_msg=""):
        self.current_result_rgb = rgb_annotated

        # Resize ảnh vừa khít Canvas mà giữ nguyên tỷ lệ
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 300)
        ih, iw, _ = rgb_annotated.shape
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))

        pil_resized = Image.fromarray(rgb_annotated).resize((nw, nh), Image.Resampling.LANCZOS)
        self.current_photo = ImageTk.PhotoImage(pil_resized)

        self.canvas.delete("all")
        self.canvas_text = None
        self.canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self.current_photo)

        # Cập nhật bảng kết quả
        fps = 1000.0 / infer_ms if infer_ms > 0 else 0
        self.lbl_metrics.config(text=f"Số biển báo: {len(detections)}  |  {infer_ms:.0f} ms ({fps:.1f} FPS)")
        if status_msg:
            self.lbl_status_bar.config(text=status_msg)

        for row in self.tree.get_children():
            self.tree.delete(row)
        for i, d in enumerate(detections, start=1):
            self.tree.insert("", tk.END, values=(i, d["class_name"], f"{d['score']*100:.1f}%"))

        # Cập nhật ảnh cắt (chỉ làm khi có phát hiện để tránh giật)
        for widget in self.crop_container.winfo_children():
            widget.destroy()
        self.crop_photos.clear()

        for i, d in enumerate(detections[:6]):
            x1, y1, x2, y2 = d["box"]
            crop = raw_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_pil = Image.fromarray(crop)
            crop_pil.thumbnail((85, 85))
            tk_crop = ImageTk.PhotoImage(crop_pil)
            self.crop_photos.append(tk_crop)

            cell = ttk.Frame(self.crop_container)
            cell.grid(row=i // 3, column=i % 3, padx=4, pady=4)
            ttk.Label(cell, image=tk_crop).pack()
            ttk.Label(cell, text=d["class_name"], font=("Arial", 8), wraplength=95, justify="center").pack()

    # ------------------------------------------
    # XỬ LÝ ẢNH / VIDEO / WEBCAM
    # ------------------------------------------
    def open_image(self):
        if self.model is None:
            messagebox.showwarning("Chờ chút", "Mô hình đang được tải, vui lòng đợi vài giây.")
            return
        self.stop_stream()

        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp")]
        )
        if not path:
            return

        self.lbl_status_bar.config(text="Đang xử lý ảnh...")
        threading.Thread(target=self._process_image_worker, args=(path,), daemon=True).start()

    def _process_image_worker(self, path):
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            self.root.after(0, lambda: messagebox.showerror("Lỗi", "Không thể đọc file ảnh này!"))
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, labels, scores, infer_ms = self._infer_raw(rgb)
        self.last_image_state = (rgb, boxes, labels, scores, infer_ms, os.path.basename(path))
        self.root.after(0, self._refresh_last_image)

    def open_video(self):
        if self.model is None:
            messagebox.showwarning("Chờ chút", "Mô hình đang được tải.")
            return
        path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return

        self.stop_stream()
        self.last_image_state = None
        self.is_running = True
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_save_img.config(state=tk.DISABLED)
        threading.Thread(target=self._stream_worker, args=(path, False), daemon=True).start()

    def open_webcam(self):
        if self.model is None:
            messagebox.showwarning("Chờ chút", "Mô hình đang được tải.")
            return
        self.stop_stream()
        self.last_image_state = None
        self.is_running = True
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_save_img.config(state=tk.DISABLED)
        threading.Thread(target=self._stream_worker, args=(0, True), daemon=True).start()

    def _stream_worker(self, source, is_webcam):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Lỗi", "Không thể mở Video/Webcam!"))
            self.root.after(0, self.stop_stream)
            return

        out_writer = None
        out_path = "ket_qua_video.mp4"
        if not is_webcam and self.save_video_var.get():
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            skip = max(1, self.skip_frames.get())
            out_writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / skip, (w, h))

        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
        frame_idx = 0

        while self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            skip = 1 if is_webcam else max(1, self.skip_frames.get())
            if frame_idx % skip == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detections, infer_ms = self.predict_frame(rgb)
                annotated = self.draw_boxes(rgb, detections)

                if out_writer is not None:
                    out_writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

                status = (
                    f"Webcam trực tiếp | Frame {frame_idx}"
                    if is_webcam else f"Đang phát Video: Frame {frame_idx}/{total_frames}"
                )
                self.root.after(0, self.update_display, annotated, rgb, detections, infer_ms, status)

            frame_idx += 1

        if out_writer is not None:
            out_writer.release()
            self.root.after(0, lambda: messagebox.showinfo("Hoàn thành", f"Đã lưu video kết quả tại:\n{os.path.abspath(out_path)}"))

        self.root.after(0, self.stop_stream)

    def stop_stream(self):
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_stop.config(state=tk.DISABLED)
        self.lbl_status_bar.config(text="Đã dừng phát.")

    def save_current_image(self):
        if self.current_result_rgb is None:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )
        if save_path:
            bgr = cv2.cvtColor(self.current_result_rgb, cv2.COLOR_RGB2BGR)
            cv2.imencode(os.path.splitext(save_path)[1], bgr)[1].tofile(save_path)
            messagebox.showinfo("Đã lưu", f"Đã lưu ảnh kết quả tại:\n{save_path}")

    def on_closing(self):
        self.stop_stream()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    # Áp dụng theme gọn đẹp cho Windows/Linux
    style = ttk.Style()
    if "clam" in style.theme_names():
        style.theme_use("clam")
    app = TrafficSignDesktopApp(root)
    root.mainloop()