# desktop_app.py
import os
import csv
import time
import threading
from datetime import datetime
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
        self._conf_val = 0.60
        self._skip_val = 2
        self.skip_frames.trace_add("write", self._on_skip_change)

        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_running = False
        self._stream_seq = 0
        self.current_result_rgb = None
        self.current_photo = None
        self.crop_photos = []  # Giữ tham chiếu ảnh crop không bị GC xóa
        self.last_image_state = None  # Lưu kết quả thô của ảnh hiện tại để lọc lại khi kéo thanh ngưỡng
        self.last_video_frame_state = None  # Lưu frame video hiện tại để lọc lại khi đang tạm dừng
        self.last_detections = []
        self.last_source_name = ""
        self.last_video_path = None

        # Điều khiển phát & tua video
        self.video_paused = False
        self.video_ended = False
        self.is_seeking = False
        self.seek_target_frame = None
        self.video_total_frames = 0
        self.video_fps = 25.0
        self.seek_var = tk.DoubleVar(value=0.0)

        # Vùng xét (ROI) chuẩn hóa [x1, y1, x2, y2] trong [0.0, 1.0]
        self.roi_box = None
        self.roi_drawing_mode = False
        self._roi_drag_start = None
        self._roi_temp_rect_id = None
        self._displayed_img_rect = None  # (ox, oy, nw, nh, iw, ih)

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
        skip_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(skip_row, text="Bước nhảy Frame (Video):").pack(side=tk.LEFT)
        ttk.Spinbox(skip_row, from_=1, to=10, textvariable=self.skip_frames, width=5).pack(side=tk.RIGHT)

        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # Vùng xét (ROI)
        self.lbl_roi_status = ttk.Label(left_frame, text="Vùng xét (ROI): Toàn bộ ảnh", font=("Arial", 8, "bold"), foreground="#333333")
        self.lbl_roi_status.pack(anchor="w", pady=(0, 4))
        roi_row = ttk.Frame(left_frame)
        roi_row.pack(fill=tk.X, pady=(0, 8))
        self.btn_draw_roi = ttk.Button(roi_row, text="✏️ Vẽ vùng ROI", command=self.toggle_roi_mode)
        self.btn_draw_roi.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        self.btn_clear_roi = ttk.Button(roi_row, text="🗑️ Xóa ROI", command=self.clear_roi, state=tk.DISABLED)
        self.btn_clear_roi.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))

        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # Các nút chức năng chính
        ttk.Button(left_frame, text="🖼️ Chọn Ảnh để nhận dạng", command=self.open_image).pack(fill=tk.X, pady=4, ipady=4)
        ttk.Button(left_frame, text="🎥 Chọn Video để nhận dạng", command=self.open_video).pack(fill=tk.X, pady=4, ipady=4)
        ttk.Button(left_frame, text="📷 Mở Webcam thời gian thực", command=self.open_webcam).pack(fill=tk.X, pady=4, ipady=4)
        self.btn_stop = ttk.Button(left_frame, text="⏹️ Dừng Video / Webcam", command=self.stop_stream, state=tk.DISABLED)
        self.btn_stop.pack(fill=tk.X, pady=4, ipady=4)

        ttk.Separator(left_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        self.btn_save_img = ttk.Button(left_frame, text="💾 Lưu Ảnh kết quả", command=self.save_current_image, state=tk.DISABLED)
        self.btn_save_img.pack(fill=tk.X, pady=3, ipady=3)
        self.btn_save_video = ttk.Button(left_frame, text="🎬 Lưu Video kết quả", command=self.save_video_dialog, state=tk.DISABLED)
        self.btn_save_video.pack(fill=tk.X, pady=3, ipady=3)
        self.btn_save_csv = ttk.Button(left_frame, text="📄 Xuất kết quả (.csv)", command=self.export_csv_dialog, state=tk.DISABLED)
        self.btn_save_csv.pack(fill=tk.X, pady=3, ipady=3)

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
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_canvas_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_mouse_up)

        # Thanh điều khiển & tua video (kiểu YouTube)
        video_bar = ttk.Frame(center_frame)
        video_bar.pack(fill=tk.X, pady=(6, 0))
        self.btn_pause = ttk.Button(video_bar, text="⏸️ Tạm dừng", width=12, command=self.toggle_pause, state=tk.DISABLED)
        self.btn_pause.pack(side=tk.LEFT, padx=(0, 6))
        self.seek_scale = ttk.Scale(video_bar, from_=0, to=100, variable=self.seek_var, command=self._on_seek_drag)
        self.seek_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.seek_scale.state(["disabled"])
        self.seek_scale.bind("<ButtonPress-1>", self._on_seek_start)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_end)
        self.lbl_video_time = ttk.Label(video_bar, text="00:00 / 00:00", font=("Arial", 9))
        self.lbl_video_time.pack(side=tk.RIGHT)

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
            if self.device.type == "cuda":
                torch.backends.cudnn.benchmark = True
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
        use_amp = self.device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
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
        roi_px = None
        if self.roi_box is not None:
            rx1 = int(self.roi_box[0] * w)
            ry1 = int(self.roi_box[1] * h)
            rx2 = int(self.roi_box[2] * w)
            ry2 = int(self.roi_box[3] * h)
            roi_px = (rx1, ry1, rx2, ry2)

        detections = []
        for box, label, score in zip(boxes, labels, scores):
            if score >= thresh:
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    if roi_px is not None:
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        if not (roi_px[0] <= cx <= roi_px[2] and roi_px[1] <= cy <= roi_px[3]):
                            continue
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

    def _on_skip_change(self, *_args):
        try:
            val = int(self.skip_frames.get())
            if 1 <= val <= 10:
                self._skip_val = val
        except (tk.TclError, ValueError):
            pass

    def _on_conf_change(self, val):
        self._conf_val = float(val)
        self.lbl_conf.config(text=f"Ngưỡng tin cậy: {self._conf_val:.2f}")
        if not self.is_running and self.last_image_state is not None:
            self._refresh_last_image()
        elif self.is_running and self.video_paused and self.last_video_frame_state is not None:
            self._refresh_paused_video_frame()

    def _refresh_paused_video_frame(self):
        rgb, boxes, labels, scores, infer_ms, status = self.last_video_frame_state
        detections = self._filter_detections(rgb, boxes, labels, scores, self._conf_val)
        annotated = self.draw_boxes(rgb, detections)
        self.update_display(annotated, rgb, detections, infer_ms, status, update_crops=True)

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
        annotated = draw_detections_pil(rgb_img, detections, palette=PALETTE)
        if self.roi_box is not None:
            h, w = annotated.shape[:2]
            rx1 = max(0, int(self.roi_box[0] * w))
            ry1 = max(0, int(self.roi_box[1] * h))
            rx2 = min(w - 1, int(self.roi_box[2] * w))
            ry2 = min(h - 1, int(self.roi_box[3] * h))
            pil_img = Image.fromarray(annotated)
            draw = ImageDraw.Draw(pil_img)
            draw.rectangle([rx1, ry1, rx2, ry2], outline=(0, 190, 255), width=3)
            font = get_unicode_font(max(16, min(26, int(min(w, h) / 32))), bold=True)
            tag = "VÙNG XÉT (ROI)"
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty1 = max(0, ry1 - th - 6)
            draw.rectangle([rx1, ty1, rx1 + tw + 8, ty1 + th + 6], fill=(0, 150, 220))
            draw.text((rx1 + 4 - tb[0], ty1 + 3 - tb[1]), tag, fill=(255, 255, 255), font=font)
            annotated = np.array(pil_img)
        return annotated

    def toggle_roi_mode(self):
        if self.current_result_rgb is None and not self.is_running:
            messagebox.showinfo("Chưa có ảnh", "Hãy mở Ảnh hoặc Video trước rồi vẽ vùng xét (ROI).")
            return
        self.roi_drawing_mode = not self.roi_drawing_mode
        if self.roi_drawing_mode:
            self.canvas.config(cursor="crosshair")
            self.lbl_status_bar.config(text="Kéo chuột trái trên khung ảnh để khoanh vùng xét (ROI)...")
        else:
            self.canvas.config(cursor="")
            self.lbl_status_bar.config(text="Đã tắt chế độ vẽ ROI.")

    def clear_roi(self):
        self.roi_box = None
        self.roi_drawing_mode = False
        self.canvas.config(cursor="")
        self.lbl_roi_status.config(text="Vùng xét (ROI): Toàn bộ ảnh")
        self.btn_clear_roi.config(state=tk.DISABLED)
        if not self.is_running and self.last_image_state is not None:
            self._refresh_last_image()
        elif self.is_running and self.video_paused and self.last_video_frame_state is not None:
            self._refresh_paused_video_frame()
        else:
            self.lbl_status_bar.config(text="Đã xóa vùng xét (ROI).")

    def _canvas_to_norm(self, cx, cy):
        if self._displayed_img_rect is None:
            return None
        ox, oy, nw, nh, _, _ = self._displayed_img_rect
        nx = max(0.0, min(1.0, (cx - ox) / nw))
        ny = max(0.0, min(1.0, (cy - oy) / nh))
        return nx, ny

    def _on_canvas_mouse_down(self, event):
        if not self.roi_drawing_mode or self._displayed_img_rect is None:
            return
        self._roi_drag_start = (event.x, event.y)
        if self._roi_temp_rect_id is not None:
            self.canvas.delete(self._roi_temp_rect_id)
        self._roi_temp_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#00beff", width=2, dash=(4, 4)
        )

    def _on_canvas_mouse_drag(self, event):
        if not self.roi_drawing_mode or self._roi_drag_start is None or self._roi_temp_rect_id is None:
            return
        x0, y0 = self._roi_drag_start
        self.canvas.coords(self._roi_temp_rect_id, x0, y0, event.x, event.y)

    def _on_canvas_mouse_up(self, event):
        if not self.roi_drawing_mode or self._roi_drag_start is None:
            return
        x0, y0 = self._roi_drag_start
        self._roi_drag_start = None
        if self._roi_temp_rect_id is not None:
            self.canvas.delete(self._roi_temp_rect_id)
            self._roi_temp_rect_id = None

        p1 = self._canvas_to_norm(x0, y0)
        p2 = self._canvas_to_norm(event.x, event.y)
        if p1 is None or p2 is None:
            return
        nx1, nx2 = sorted([p1[0], p2[0]])
        ny1, ny2 = sorted([p1[1], p2[1]])

        self.roi_drawing_mode = False
        self.canvas.config(cursor="")
        if (nx2 - nx1) < 0.02 or (ny2 - ny1) < 0.02:
            self.lbl_status_bar.config(text="Vùng ROI quá nhỏ, vui lòng kéo rộng hơn.")
            return

        self.roi_box = (nx1, ny1, nx2, ny2)
        _, _, _, _, iw, ih = self._displayed_img_rect
        self.lbl_roi_status.config(
            text=f"ROI: ({int(nx1*iw)}, {int(ny1*ih)})→({int(nx2*iw)}, {int(ny2*ih)})"
        )
        self.btn_clear_roi.config(state=tk.NORMAL)
        if not self.is_running and self.last_image_state is not None:
            self._refresh_last_image()
        elif self.is_running and self.video_paused and self.last_video_frame_state is not None:
            self._refresh_paused_video_frame()
        else:
            self.lbl_status_bar.config(text="Đã áp dụng vùng xét (ROI).")

    def _on_canvas_resize(self, event):
        if self.canvas_text is not None and self.current_result_rgb is None:
            self.canvas.coords(self.canvas_text, event.width // 2, event.height // 2)
            self.canvas.itemconfigure(self.canvas_text, width=max(200, event.width - 40))

    # ------------------------------------------
    # CẬP NHẬT GIAO DIỆN HIỂN THỊ
    # ------------------------------------------
    def update_display(self, rgb_annotated, raw_rgb, detections, infer_ms, status_msg="", update_crops=True):
        self.current_result_rgb = rgb_annotated

        # Resize ảnh vừa khít Canvas mà giữ nguyên tỷ lệ
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 300)
        ih, iw, _ = rgb_annotated.shape
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))

        resample = Image.Resampling.BILINEAR if self.is_running else Image.Resampling.LANCZOS
        pil_resized = Image.fromarray(rgb_annotated).resize((nw, nh), resample)
        self.current_photo = ImageTk.PhotoImage(pil_resized)

        self.canvas.delete("all")
        self.canvas_text = None
        ox = (cw - nw) / 2.0
        oy = (ch - nh) / 2.0
        self._displayed_img_rect = (ox, oy, nw, nh, iw, ih)
        self.canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self.current_photo)

        self.last_detections = detections
        self.btn_save_csv.config(state=tk.NORMAL)

        # Cập nhật bảng kết quả
        fps = 1000.0 / infer_ms if infer_ms > 0 else 0
        self.lbl_metrics.config(text=f"Số biển báo: {len(detections)}  |  {infer_ms:.0f} ms ({fps:.1f} FPS)")
        if status_msg:
            self.lbl_status_bar.config(text=status_msg)

        for row in self.tree.get_children():
            self.tree.delete(row)
        for i, d in enumerate(detections, start=1):
            self.tree.insert("", tk.END, values=(i, d["class_name"], f"{d['score']*100:.1f}%"))

        if not update_crops:
            return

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
        filename = os.path.basename(path)
        self.last_source_name = filename
        self.last_image_state = (rgb, boxes, labels, scores, infer_ms, filename)
        self.root.after(0, self._on_image_processed)

    def _on_image_processed(self):
        self._refresh_last_image()
        self.lbl_status_bar.config(text=f"Đã xử lý xong ảnh: {self.last_source_name}")

    def open_video(self):
        if self.model is None:
            messagebox.showwarning("Chờ chút", "Mô hình đang được tải.")
            return
        path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return

        self.stop_stream()
        self.last_image_state = None
        self.last_video_path = path
        self.is_running = True
        self._stream_seq += 1
        stream_id = self._stream_seq
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_save_img.config(state=tk.DISABLED)
        self.btn_save_video.config(state=tk.NORMAL)
        threading.Thread(target=self._stream_worker, args=(path, False, stream_id), daemon=True).start()

    def open_webcam(self):
        if self.model is None:
            messagebox.showwarning("Chờ chút", "Mô hình đang được tải.")
            return
        self.stop_stream()
        self.last_image_state = None
        self.last_video_path = None
        self.is_running = True
        self._stream_seq += 1
        stream_id = self._stream_seq
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_save_img.config(state=tk.DISABLED)
        self.btn_save_video.config(state=tk.DISABLED)
        threading.Thread(target=self._stream_worker, args=(0, True, stream_id), daemon=True).start()

    @staticmethod
    def _fmt_time(seconds):
        s = max(0, int(seconds))
        return f"{s // 60:02d}:{s % 60:02d}"

    def toggle_pause(self):
        if not self.is_running:
            return
        if self.video_ended:
            self.video_ended = False
            self.video_paused = False
            self.seek_target_frame = 0
            self.btn_pause.config(text="⏸️ Tạm dừng")
            self.btn_save_img.config(state=tk.DISABLED)
            self.lbl_status_bar.config(text="Đang phát lại video...")
            return
        self.video_paused = not self.video_paused
        self.btn_pause.config(text="▶️ Tiếp tục" if self.video_paused else "⏸️ Tạm dừng")
        if self.video_paused and self.current_result_rgb is not None:
            self.btn_save_img.config(state=tk.NORMAL)
        else:
            self.btn_save_img.config(state=tk.DISABLED)
        self.lbl_status_bar.config(text="Đã tạm dừng video (có thể bấm Lưu Ảnh kết quả)." if self.video_paused else "Đang phát video...")

    def _on_seek_start(self, _event):
        if self.is_running and self.video_total_frames > 0:
            self.is_seeking = True

    def _on_seek_drag(self, val):
        if self.is_seeking and self.video_total_frames > 0:
            cur_s = float(val) / max(1.0, self.video_fps)
            tot_s = self.video_total_frames / max(1.0, self.video_fps)
            self.lbl_video_time.config(text=f"{self._fmt_time(cur_s)} / {self._fmt_time(tot_s)}")

    def _on_seek_end(self, _event):
        if self.is_running and self.video_total_frames > 0:
            self.video_ended = False
            self.seek_target_frame = max(0, min(self.video_total_frames - 1, int(round(self.seek_var.get()))))
            self.is_seeking = False

    def _update_seek_ui(self, frame_idx):
        if not self.is_seeking and self.video_total_frames > 0:
            self.seek_var.set(frame_idx)
            cur_s = frame_idx / max(1.0, self.video_fps)
            tot_s = self.video_total_frames / max(1.0, self.video_fps)
            self.lbl_video_time.config(text=f"{self._fmt_time(cur_s)} / {self._fmt_time(tot_s)}")

    def _stream_worker(self, source, is_webcam, stream_id):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Lỗi", "Không thể mở Video/Webcam!"))
            self.root.after(0, self.stop_stream)
            return

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
            self.video_fps = fps
            self.video_total_frames = total_frames
            self.video_paused = False
            self.video_ended = False
            self.seek_target_frame = None
            self.last_source_name = "Webcam" if is_webcam else os.path.basename(str(source))

            if not is_webcam and total_frames > 0:
                def _init_bar():
                    self.seek_scale.configure(to=max(1, total_frames - 1))
                    self.seek_scale.state(["!disabled"])
                    self.seek_var.set(0)
                    self.btn_pause.config(text="⏸️ Tạm dừng", state=tk.NORMAL)
                    self.lbl_video_time.config(text=f"00:00 / {self._fmt_time(total_frames / max(1.0, fps))}")
                self.root.after(0, _init_bar)

            frame_idx = 0
            last_raw = None

            while self.is_running and stream_id == self._stream_seq and cap.isOpened():
                if self.seek_target_frame is not None:
                    target = self.seek_target_frame
                    self.seek_target_frame = None
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    frame_idx = target
                    last_raw = None
                elif self.video_paused:
                    time.sleep(0.05)
                    continue

                t_loop = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    if is_webcam:
                        break
                    self.video_paused = True
                    self.video_ended = True
                    def _on_video_end():
                        self.btn_pause.config(text="▶️ Phát lại")
                        if self.current_result_rgb is not None:
                            self.btn_save_img.config(state=tk.NORMAL)
                        self.lbl_status_bar.config(text="Đã phát hết video (kéo thanh tua để xem lại hoặc bấm Phát lại).")
                    self.root.after(0, _on_video_end)
                    time.sleep(0.05)
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                skip = 1 if is_webcam else max(1, self._skip_val)
                need_infer = (last_raw is None) or (frame_idx % skip == 0)

                if need_infer:
                    boxes, labels, scores, infer_ms = self._infer_raw(rgb)
                    last_raw = (boxes, labels, scores, infer_ms)
                    update_crops = True
                else:
                    boxes, labels, scores, infer_ms = last_raw
                    update_crops = False

                detections = self._filter_detections(rgb, boxes, labels, scores, self._conf_val)
                annotated = self.draw_boxes(rgb, detections)

                status = (
                    f"Webcam trực tiếp | Frame {frame_idx}"
                    if is_webcam else f"Đang phát Video: Frame {frame_idx}/{total_frames}"
                )
                if self.is_running and stream_id == self._stream_seq:
                    self.last_video_frame_state = (rgb, boxes, labels, scores, infer_ms, status)
                    self.root.after(0, self.update_display, annotated, rgb, detections, infer_ms, status, update_crops)
                    if not is_webcam and total_frames > 0:
                        self.root.after(0, self._update_seek_ui, frame_idx)

                frame_idx += 1
                if not is_webcam:
                    elapsed = time.perf_counter() - t_loop
                    target_dt = 1.0 / max(1.0, fps)
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)
                    else:
                        time.sleep(0.001)
        finally:
            cap.release()

        if stream_id == self._stream_seq:
            self.root.after(0, self.stop_stream)

    def stop_stream(self):
        self.is_running = False
        self._stream_seq += 1
        self.video_paused = False
        self.is_seeking = False
        self.btn_stop.config(state=tk.DISABLED)
        self.btn_pause.config(text="⏸️ Tạm dừng", state=tk.DISABLED)
        self.seek_scale.state(["disabled"])
        if self.current_result_rgb is not None:
            self.btn_save_img.config(state=tk.NORMAL)
        self.lbl_status_bar.config(text="Đã dừng phát.")

    def save_video_dialog(self):
        if not self.last_video_path or not os.path.exists(self.last_video_path):
            messagebox.showinfo("Chưa có video", "Hãy chọn Video để nhận dạng trước rồi bấm Lưu Video kết quả.")
            return
        base_name = os.path.splitext(os.path.basename(self.last_video_path))[0]
        save_path = filedialog.asksaveasfilename(
            title="Chọn nơi lưu video kết quả",
            initialdir=os.path.dirname(self.last_video_path),
            initialfile=f"{base_name}_ket_qua.mp4",
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4"), ("AVI Video", "*.avi")]
        )
        if not save_path:
            return
        self.stop_stream()
        self.btn_save_video.config(state=tk.DISABLED)
        self.lbl_status_bar.config(text="Đang xuất video kết quả, vui lòng chờ...")
        threading.Thread(
            target=self._export_video_worker, args=(self.last_video_path, save_path), daemon=True
        ).start()

    def _export_video_worker(self, src_path, out_path):
        cap = cv2.VideoCapture(src_path)
        if not cap.isOpened():
            self.root.after(0, lambda: [
                messagebox.showerror("Lỗi", "Không thể đọc lại video nguồn!"),
                self.btn_save_video.config(state=tk.NORMAL)
            ])
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = cv2.VideoWriter_fourcc(*("XVID" if out_path.lower().endswith(".avi") else "mp4v"))
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        skip = max(1, self._skip_val)
        thresh = self._conf_val
        frame_idx = 0
        last_raw = None

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if last_raw is None or frame_idx % skip == 0:
                    last_raw = self._infer_raw(rgb)
                boxes, labels, scores, _ = last_raw
                detections = self._filter_detections(rgb, boxes, labels, scores, thresh)
                annotated = self.draw_boxes(rgb, detections)
                writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

                frame_idx += 1
                if frame_idx % 10 == 0 or frame_idx == total_frames:
                    self.root.after(
                        0, lambda i=frame_idx, tot=total_frames: self.lbl_status_bar.config(
                            text=f"Đang lưu video kết quả: {i}/{tot} frames..."
                        )
                    )
        finally:
            cap.release()
            writer.release()

        self.root.after(0, lambda: [
            self.btn_save_video.config(state=tk.NORMAL),
            self.lbl_status_bar.config(text=f"Đã lưu video kết quả tại: {out_path}"),
            messagebox.showinfo("Hoàn thành", f"Đã lưu video kết quả tại:\n{os.path.abspath(out_path)}")
        ])

    def save_detections_to_csv(self, detections, source_name, csv_path="outputs/ket_qua_nhan_dang.csv", append=True):
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        write_header = (not append) or (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
        mode = "a" if append else "w"
        roi_str = (
            f"({self.roi_box[0]:.3f},{self.roi_box[1]:.3f},{self.roi_box[2]:.3f},{self.roi_box[3]:.3f})"
            if self.roi_box is not None else "Toan bo anh"
        )
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(csv_path, mode, newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["Thoi_gian", "Nguon", "STT", "Loai_bien_bao", "Do_tin_cay_%", "Toa_do_box", "Vung_ROI"])
            if detections:
                for i, d in enumerate(detections, start=1):
                    writer.writerow([now_str, source_name, i, d["class_name"], f"{d['score']*100:.2f}", str(d["box"]), roi_str])
            else:
                writer.writerow([now_str, source_name, 0, "Khong phat hien", "0.00", "", roi_str])
        return csv_path

    def export_csv_dialog(self):
        if self.current_result_rgb is None:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="ket_qua_nhan_dang.csv",
            filetypes=[("CSV File", "*.csv")]
        )
        if save_path:
            src_name = self.last_source_name or "Stream_Frame"
            self.save_detections_to_csv(self.last_detections, src_name, csv_path=save_path, append=False)
            messagebox.showinfo("Đã xuất CSV", f"Đã lưu bảng kết quả nhận dạng tại:\n{save_path}")

    def save_current_image(self):
        if self.current_result_rgb is None:
            return
        base_src = os.path.splitext(self.last_source_name)[0] if self.last_source_name else "frame"
        save_path = filedialog.asksaveasfilename(
            title="Chọn nơi lưu ảnh kết quả",
            initialfile=f"ket_qua_{base_src}.png",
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