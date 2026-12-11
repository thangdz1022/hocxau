# Nội dung Slide Thuyết trình: Phát hiện và Nhận dạng Biển báo Giao thông sử dụng Mô hình mạng CNNs R-CNN (Faster R-CNN)

> [!TIP]
> Bộ slide được chia sẵn theo từng trang (Slide 1 → Slide 14), giữ ngôn ngữ ngắn gọn để dán trực tiếp vào PowerPoint / Canva / Google Slides. Mỗi bước đều có mục **[Hình minh họa cần chèn]** để bạn chụp màn hình từ app hoặc lấy ảnh thực tế đưa vào.

---

## Trang 1 (Slide 1): Trang bìa & Lời mở đầu

**Tiêu đề đề tài:**
**PHÁT HIỆN VÀ NHẬN DẠNG CÁC BIỂN BÁO GIAO THÔNG SỬ DỤNG MÔ HÌNH MẠNG CNNs R-CNN**

### Lời mở đầu
* **Bối cảnh:** Hệ thống giao thông đường bộ Việt Nam ngày càng phức tạp với mật độ phương tiện cao; việc quan sát sót hoặc nhận diện nhầm biển báo dễ dẫn đến vi phạm và mất an toàn.
* **Vai trò của AI / Thị giác máy tính:** Tự động phát hiện (vị trí) và phân loại (loại biển báo) là nền tảng cốt lõi cho hệ thống hỗ trợ lái xe nâng cao (**ADAS**), xe tự hành và camera giám sát giao thông.
* **Mục tiêu bài làm:** Xây dựng hệ thống hoàn chỉnh từ khâu xử lý dữ liệu, huấn luyện mô hình **Faster R-CNN (CNNs R-CNN)** trên tập biển báo Việt Nam (**56 loại biển**), đến triển khai ứng dụng Desktop nhận dạng ảnh, video và webcam trực tiếp.

> **[Hình minh họa cần chèn]:** Ảnh tổng quan một khung cảnh đường phố Việt Nam có nhiều biển báo được hệ thống khoanh khung và gắn nhãn tiếng Việt.

---

## CHƯƠNG 1: GIỚI THIỆU BÀI TOÁN & DỮ LIỆU

### Slide 2: Mục đích, Đặt vấn đề & Mô hình sử dụng
* **Mô hình sử dụng:** **Faster R-CNN** (`fasterrcnn_resnet50_fpn_v2` — thuộc họ mạng CNNs R-CNN 2 giai đoạn với backbone CNN **ResNet-50 + FPN v2**).
* **Mục đích nghiên cứu:**
  * Phát hiện chính xác tọa độ các biển báo xuất hiện trong ảnh/video thực tế.
  * Phân loại đúng mã biển báo theo quy chuẩn **QCVN 41:2019/BGTVT** và hiển thị tên tiếng Việt trực quan cho người dùng.
* **Thách thức của bài toán thực tế:**
  * Biển báo ngoài đường thường có **kích thước nhỏ** so với toàn khung hình (`640×640`).
  * Điều kiện ánh sáng thay đổi (ngược sáng, bóng râm, nhòe chuyển động), bị che khuất một phần.
  * Số lượng lớp lớn (**56 loại biển**) và có nhiều cặp biển giống nhau chỉ khác hướng mũi tên (rẽ trái / rẽ phải).

> **[Hình minh họa cần chèn]:** 2–3 ảnh minh họa các tình huống khó (biển nhỏ ở xa, nhiều biển sát nhau trên giá long môn, ảnh bị ngược sáng/chuyển động).

---

### Slide 3: Nguồn dữ liệu & Đặc điểm bộ dữ liệu
* **Nguồn dữ liệu:** Bộ ảnh biển báo giao thông Việt Nam định dạng **YOLO** (từ nguồn cộng đồng Roboflow / VNTS — ảnh đường phố thực tế kích thước chuẩn `640×640`).
* **Quy mô dữ liệu:** Tổng cộng **9.635 ảnh** và **9.635 file nhãn `.txt`** tương ứng, chia làm 3 tập:

| Tập dữ liệu | Số lượng ảnh | Số file nhãn rỗng (nền) | Tỷ lệ |
| :--- | :---: | :---: | :---: |
| **Train (Huấn luyện)** | 6.750 | 331 | ~70.1% |
| **Validation (Kiểm định)** | 1.922 | 87 | ~19.9% |
| **Test (Kiểm thử)** | 963 | 52 | ~10.0% |
| **Tổng cộng** | **9.635** | **470** | **100%** |

* **Số lượng lớp:** **56 lớp biển báo** (`DP-135`, nhóm cấm `P-*`, hiệu lệnh `R-*`, biển phụ `S-509a`, nguy hiểm `W-*`) + **1 lớp nền (`__background__`)** = **57 lớp**.
* **Đặc điểm phân bố:** Có hiện tượng **mất cân bằng dữ liệu** giữa các biển phổ biến (hàng trăm–nghìn mẫu như `P-102`, `P-130`, `W-245a`) và các biển hiếm (`W-235`: 4 mẫu, `P-245a`: 4 mẫu, `W-219`: 5 mẫu, `P-128`: 7 mẫu).

> **[Hình minh họa cần chèn]:** Ảnh mẫu trong `data/train/images` kèm nội dung file nhãn `.txt` và biểu đồ cột phân bố số lượng ảnh `Train / Val / Test`.

---

## CHƯƠNG 2: PHƯƠNG PHÁP GIẢI QUYẾT VẤN ĐỀ — PHÁT HIỆN VÀ NHẬN DẠNG BIỂN BÁO GIAO THÔNG SỬ DỤNG MÔ HÌNH MẠNG CNNs R-CNN

### Slide 4: Tổng quan phương pháp Faster R-CNN & So sánh với YOLOv8 (YOLO)
* **Tên phương pháp:** **Faster R-CNN** (`fasterrcnn_resnet50_fpn_v2`) — thế hệ hoàn chỉnh nhất thuộc họ **CNNs R-CNN (Region-based Convolutional Neural Networks)**.
* **Cơ chế hoạt động 2 giai đoạn (Two-Stage Detector):**
  1. **Giai đoạn 1:** Mạng CNN trích xuất đặc trưng (**ResNet-50 + FPN v2**) kết hợp **RPN (Region Proposal Network)** sinh ra các vùng đề xuất (proposals) có khả năng chứa biển báo.
  2. **Giai đoạn 2:** **RoI Align** trích xuất đặc trưng chuẩn xác từ từng vùng đề xuất rồi đưa qua **Fast R-CNN Predictor** để phân loại vào **57 lớp** và tinh chỉnh lại tọa độ khung bao.
* **Lý do chọn Faster R-CNN:** Độ chính xác cao với vật thể kích thước nhỏ (nhờ cấu trúc kim tự tháp đặc trưng **FPN** đa tỷ lệ), phù hợp bài toán nhận dạng biển báo từ xa.

* **So sánh Faster R-CNN với YOLOv8 (YOLO):**
  * **YOLOv8 có phát hiện đối tượng không?** → **Có**, cả Faster R-CNN và YOLOv8 đều là mô hình **Object Detection** (vừa định vị bounding box, vừa phân loại lớp).
  * **Điểm khác nhau cốt lõi:**

| Tiêu chí | Faster R-CNN (CNNs R-CNN) | YOLOv8 (YOLO) |
| :--- | :--- | :--- |
| **Kiến trúc** | **2 giai đoạn** (`RPN` đề xuất vùng → `RoI Align` phân loại) | **1 giai đoạn** (Anchor-free, dự đoán trực tiếp trong 1 lần quét) |
| **Độ chính xác biển nhỏ** | Rất cao nhờ FPN v2 + RoI Align | Nhanh nhưng dễ sót biển rất nhỏ ở xa hơn |
| **Tốc độ (FPS)** | Chậm hơn (~8,9 FPS trên GPU 4 GB với FP16 AMP) | Rất nhanh (Real-time 30–60+ FPS) |

> **[Hình minh họa cần chèn]:** Sơ đồ kiến trúc tổng quan 2 giai đoạn của Faster R-CNN và bảng so sánh với kiến trúc 1 giai đoạn của YOLOv8.

---

### Slide 5: Pipeline chi tiết của hệ thống

```mermaid
flowchart LR
    A["1. Ảnh đầu vào (640x640)"] --> B["2. Tiền xử lý & Augmentation (Albumentations)"]
    B --> C["3. CNN Backbone (ResNet-50 + FPN v2)"]
    C --> D["4. RPN (Đề xuất vùng)"]
    C --> E["5. RoI Align"]
    D --> E
    E --> F["6. Box Predictor (57 lớp + BBox)"]
    F --> G["7. Hậu xử lý (NMS + Lọc ngưỡng + Ánh xạ tiếng Việt)"]
```

> **[Hình minh họa cần chèn]:** Xuất sơ đồ Pipeline trên thành ảnh hoặc vẽ lại bằng SmartArt trong PowerPoint để trình chiếu.

---

### Slide 6: Chi tiết từng bước trong Pipeline (Bước 1 → Bước 3)
* **Bước 1 – Đọc & Tiền xử lý dữ liệu (`src/dataset.py`):**
  * Chuyển hệ màu `BGR → RGB`, chuẩn hóa pixel `[0, 1]`.
  * Chuyển tọa độ nhãn YOLO `(x_center, y_center, w, h)` chuẩn hóa `[0, 1]` sang tọa độ Pascal VOC `[x_min, y_min, x_max, y_max]`.
  * Cộng `+1` cho `class_id` (vì lớp `0` quy định là `__background__`).
* **Bước 2 – Tăng cường dữ liệu (`Albumentations`):**
  * Áp dụng `RandomBrightnessContrast(p=0.3)` và `MotionBlur(p=0.2)` để mô phỏng ánh sáng và chuyển động thực tế.
  * **Không dùng `HorizontalFlip`** vì bộ nhãn có các cặp biển đối xứng trái/phải (`P-123a`/`P-123b`, `W-201a`/`W-201b`, `W-207b`/`W-207c`).
* **Bước 3 – Trích xuất đặc trưng CNN Backbone (`ResNet-50 + FPN v2`):**
  * Tạo bản đồ đặc trưng đa tỷ lệ (Feature Pyramid) giúp nhận diện đồng thời biển báo nhỏ ở xa và biển báo lớn ở gần.

> **[Hình minh họa cần chèn]:** Ảnh trước/sau khi qua bước Augmentation (độ sáng, mờ chuyển động) và ảnh minh họa việc chuyển box từ YOLO sang khung chữ nhật.

---

### Slide 7: Chi tiết từng bước trong Pipeline (Bước 4 → Bước 7) & Quy mô tham số
* **Bước 4 – RPN (Region Proposal Network):** Quét các neo (anchors) trên feature map để đề xuất các vùng ứng viên chứa biển báo.
* **Bước 5 & 6 – RoI Align & `FastRCNNPredictor`:** Cắt vùng đặc trưng đồng nhất kích thước và dự đoán xác suất **57 lớp** + tọa độ khung tinh chỉnh.
* **Bước 7 – Hậu xử lý & Hiển thị (`src/sign_names.py`):**
  * Loại bỏ khung trùng lặp (**NMS**), lọc theo **Ngưỡng tin cậy** (`0.10 – 0.95`).
  * Ánh xạ mã biển báo (VD: `P-106a`) sang tên tiếng Việt (`P-106a - Cấm xe ô tô tải`) kèm thuật toán chống đè chữ khi nhiều biển đứng cạnh nhau.

* **Tổng số tham số mô hình đang sử dụng (`FasterRCNN_ResNet50_FPN_V2`, 57 lớp):**

| Thành phần mạng | Số lượng tham số | Tỷ lệ |
| :--- | :---: | :---: |
| **Backbone (ResNet-50 + FPN v2)** | 26.854.464 | 61.68% |
| **RPN (Region Proposal Network)** | 1.184.015 | 2.72% |
| **RoI Heads (RoI Align + FastRCNNPredictor)** | 15.499.549 | 35.60% |
| **Tổng cộng (100% Trainable)** | **43.538.028 (~43.54M)** | **100%** |

> **[Hình minh họa cần chèn]:** Ảnh minh họa quá trình RPN đề xuất vùng → RoI Align → kết quả sau khi lọc NMS và vẽ nhãn tiếng Việt chống đè chữ.

---

## CHƯƠNG 3: XÂY DỰNG HỆ THỐNG, HUẤN LUYỆN & ĐÁNH GIÁ

### Slide 8: Công nghệ & Kiến trúc xây dựng hệ thống
* **Ngôn ngữ & Thư viện lõi:**
  * **Python 3.10**, **PyTorch `2.14.1+cu130`**, **Torchvision `0.29.1+cu130`**.
  * **Albumentations `2.0.8`** (tăng cường dữ liệu), **TorchMetrics `1.9.0`** (tính mAP), **OpenCV**, **Pillow**.
* **Phần cứng huấn luyện & suy luận:**
  * GPU **NVIDIA GeForce RTX 3050 Ti Laptop** (4 GB VRAM, Driver `621.40` / CUDA `13.5`).
* **Cấu trúc mã nguồn dự án:**
  * `src/dataset.py` & `src/model_rcnn.py`: nạp dữ liệu YOLO và khởi tạo mô hình Faster R-CNN 57 lớp.
  * `src/sign_names.py`: bảng ánh xạ 56 biển báo tiếng Việt & vẽ khung chống đè chữ.
  * `train_rcnn.py`: huấn luyện GPU với Mixed Precision FP16 và lưu checkpoint tự động.
  * `desktop_app.py` (**Tkinter**): ứng dụng Desktop nhận dạng Ảnh, Video, Webcam, lọc ngưỡng tức thì, **vẽ vùng xét (ROI)**, **thanh tua video kiểu YouTube** (`Tạm dừng / Phát lại`), **lưu ảnh frame đang dừng** và chủ động **lưu Video (`.mp4/.avi`) / xuất bảng (`.csv`)**.

> **[Hình minh họa cần chèn]:** Sơ đồ cấu trúc thư mục dự án hoặc ảnh chụp màn hình giao diện `desktop_app.py`.

---

### Slide 9: Tham số huấn luyện (Hyperparameters) & Tối ưu GPU
* **Bảng tham số huấn luyện thực tế (`train_rcnn.py`):**

| Tham số | Giá trị cấu hình | Ghi chú |
| :--- | :--- | :--- |
| `NUM_CLASSES` | `57` (`56 + 1`) | 56 lớp biển báo + 1 background |
| `min_size` / `max_size` | `640 × 640` | Giữ đúng kích thước gốc, không upscale lên `800×800` |
| `BATCH_SIZE` | `2` | Tối ưu cho GPU 4 GB VRAM |
| `Optimizer` | `SGD` | `lr = 0.005`, `momentum = 0.9`, `weight_decay = 0.0005` |
| `LR Scheduler` | `StepLR` | `step_size = 7`, `gamma = 0.1` |
| `Precision` | `FP16 AMP` | `torch.amp.autocast("cuda")` + `GradScaler` |
| `NUM_EPOCHS` & `Early Stopping` | `20` epoch (`PATIENCE = 5`) | Tự dừng sớm nếu `mAP@0.5` không tăng (`MIN_DELTA = 0.001`) qua 5 epoch |
| `DataLoader` | `num_workers = 2` | Bật `pin_memory=True`, `persistent_workers=True` |

* **Hiệu quả tối ưu tốc độ trên GPU RTX 3050 Ti:**
  * Trước tối ưu (`FP32 + 800px`, `batch=2`): ~`5.12 giây/batch` (`0.39 ảnh/s`), tốn `3.566 MB` VRAM.
  * Sau tối ưu (`FP16 AMP + 640px`, `batch=2`): **`0.279 giây/batch`** (`7.17 ảnh/s`), tốn **`1.757 MB` VRAM** → **nhanh hơn ~18 lần**.

> **[Hình minh họa cần chèn]:** Ảnh chụp Terminal lúc đang chạy `train_rcnn.py` (`Using device: cuda`, thanh tiến trình `Training` / `Evaluating`) và bảng so sánh tốc độ trước/sau tối ưu.

---

### Slide 10: Hệ số đánh giá mô hình (Evaluation Metrics & IoU)
* **IoU (Intersection over Union):** Đo mức độ trùng khớp giữa khung dự đoán ($B_p$) và khung nhãn thật ($B_{gt}$):
  $$\text{IoU} = \frac{\text{Diện tích giao }(B_p \cap B_{gt})}{\text{Diện tích hợp }(B_p \cup B_{gt})}$$
  * Một dự đoán được tính là **đúng (True Positive)** khi $\text{IoU} \ge \text{ngưỡng}$ (thường là `0.50`) và **đúng lớp biển báo**.
* **Precision & Recall:**
  * **Precision:** Tỷ lệ khung dự đoán là đúng trong tổng số khung mô hình đưa ra.
  * **Recall:** Tỷ lệ biển báo thật được mô hình tìm thấy.
* **mAP (Mean Average Precision) — Thước đo chính (`MeanAveragePrecision`):**
  * **`mAP@0.5`:** Trung bình độ chính xác AP của cả 56 lớp tại ngưỡng $\text{IoU} = 0.50$.
  * **`mAP@0.5:0.95`:** Trung bình AP trên 10 mức ngưỡng IoU từ `0.50` đến `0.95` (bước nhảy `0.05`) — đánh giá rất khắt khe độ khít của khung bao.

> **[Hình minh họa cần chèn]:** Hình minh họa trực quan công thức IoU (phần giao / phần hợp của 2 hình chữ nhật).

---

### Slide 11: Kết quả huấn luyện & Chạy thử trên ứng dụng
* **Kết quả đánh giá trên tập Validation (`1.922` ảnh, 56 lớp):**
  * **`mAP@0.5 = 0.9444` (94.44%)**
  * **`mAP@0.5:0.95 = 0.8030` (80.30%)**
* **Chạy thử nghiệm trên ứng dụng Desktop (`desktop_app.py`):**
  * Ảnh đường phố thực tế (`data/test/images`): nhận dạng chính xác các biển như `P-102`, `P-106a`, `P-127`, `P-130`, `P-131a`, `R-302a`, `W-245a`... với độ tin cậy **`99% – 100%`**.
  * Tốc độ suy luận với **FP16 AMP** trên GPU RTX 3050 Ti đạt **`~113,0 ms/ảnh` (`~8,9 FPS`)** (nhanh hơn ~3,4 lần so với FP32), kết hợp cơ chế **giữ khung kết quả (Frame Carry-over)** giúp phát video mượt mà, nhãn tiếng Việt in đậm cỡ lớn (`22–32px`), hỗ trợ kéo thanh **Ngưỡng tin cậy**, **tua video**, **khoanh vùng xét (ROI)** và **lưu kết quả ra Ảnh (kể cả frame đang dừng), Video và CSV**.

> **[Hình minh họa cần chèn]:** Ảnh chụp màn hình `desktop_app.py` đã nhận dạng thành công 4 biển báo (`#1 P-130`, `#2/#3/#4 P-127`) kèm bảng chi tiết và ảnh cắt crop bên phải.

---

### Slide 12: Đánh giá chi tiết phương pháp (Ưu điểm & Hạn chế)
* **Ưu điểm của Faster R-CNN (`ResNet-50 FPN v2`):**
  * Độ chính xác định vị và phân loại rất cao (`mAP@0.5 = 94.44%`, `mAP@0.5:0.95 = 80.30%`).
  * Nhờ FPN đa tỷ lệ và cơ chế 2 giai đoạn, mô hình bắt tốt **các biển báo kích thước nhỏ** gắn trên giá long môn hoặc ở khoảng cách xa.
  * Tận dụng tốt **Transfer Learning** từ trọng số pretrained COCO.
* **Hạn chế còn tồn tại:**
  * **Tốc độ suy luận:** Khoảng ~2.6 FPS trên GPU laptop, phù hợp xử lý ảnh, video offline (kèm skip frame) hơn là hệ thống nhúng thời gian thực tốc độ cao (30–60 FPS) như YOLO.
  * **Nhạy cảm với mất cân bằng dữ liệu:** Các lớp có quá ít mẫu trong tập train (`W-235`: 4 mẫu, `P-245a`: 4 mẫu, `W-219`: 5 mẫu) cho điểm tin cậy thấp và dễ nhầm sang biển tam giác vàng khác.
  * **Phụ thuộc tỷ lệ ảnh (Scale):** Tập train toàn ảnh đường phố (biển nhỏ), nên nếu đưa ảnh chụp quá cận cảnh (1 biển chiếm ~70% khung hình), độ tin cậy bị giảm.

> **[Hình minh họa cần chèn]:** So sánh 1 ca thành công (ảnh đường phố nhận đúng 99.9%) và 1 ca hạn chế (biển hiếm `W-235` chụp cận cảnh).

---

## CHƯƠNG 4: KẾT LUẬN & HƯỚNG PHÁT TRIỂN

### Slide 13: Kết luận & Hướng phát triển
* **Kết luận:**
  * Đã xây dựng và huấn luyện thành công mô hình **Faster R-CNN (`ResNet-50 FPN v2`)** với **43.54 triệu tham số** cho **56 loại biển báo giao thông Việt Nam**, đạt **`mAP@0.5 = 94.44%`** và **`mAP@0.5:0.95 = 80.30%`**.
  * Tối ưu thành công quá trình huấn luyện trên GPU laptop 4 GB VRAM nhờ **FP16 AMP** và giữ nguyên kích thước `640×640` (tăng tốc ~18 lần).
  * Hoàn thiện phần mềm **Desktop (Tkinter)** hiển thị đầy đủ mã và tên tiếng Việt, bảng thống kê, ảnh cắt vùng biển báo, xử lý video và webcam.
* **Hướng phát triển:**
  * Thu thập và tăng cường thêm dữ liệu cho các lớp biển báo hiếm (`< 30` mẫu) và đa dạng hóa góc chụp cận cảnh.
  * Tích hợp thêm mô-đun **OCR** để đọc các trị số trên biển tốc độ, trọng tải, chiều cao thay vì phải tách quá nhiều lớp riêng.
  * Thử nghiệm nén mô hình (ONNX / TensorRT) hoặc đối chiếu với mô hình 1 giai đoạn (YOLO / RT-DETR) để tăng FPS cho video thời gian thực.

> **[Hình minh họa cần chèn]:** Slide cảm ơn ("Cảm ơn thầy/cô và các bạn đã lắng nghe!") kèm ảnh giao diện app đang hoạt động.
