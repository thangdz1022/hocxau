# src/sign_names.py
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIGN_NAMES_VI = {
    "DP-135": "Hết tất cả các lệnh cấm",
    "P-102": "Cấm đi ngược chiều",
    "P-103a": "Cấm xe ô tô",
    "P-103b": "Cấm xe ô tô rẽ phải",
    "P-103c": "Cấm xe ô tô rẽ trái",
    "P-104": "Cấm xe máy",
    "P-106a": "Cấm xe ô tô tải",
    "P-106b": "Cấm xe ô tô tải (theo trọng tải)",
    "P-107a": "Cấm xe ô tô khách",
    "P-112": "Cấm người đi bộ",
    "P-115": "Hạn chế trọng tải toàn bộ xe",
    "P-117": "Hạn chế chiều cao",
    "P-123a": "Cấm rẽ trái",
    "P-123b": "Cấm rẽ phải",
    "P-124a": "Cấm quay đầu xe",
    "P-124b": "Cấm ô tô quay đầu xe",
    "P-124c": "Cấm rẽ trái và quay đầu xe",
    "P-127": "Tốc độ tối đa cho phép",
    "P-128": "Cấm sử dụng còi",
    "P-130": "Cấm dừng xe và đỗ xe",
    "P-131a": "Cấm đỗ xe",
    "P-137": "Cấm rẽ trái và rẽ phải",
    "P-245a": "Đi chậm",
    "R-301c": "Chỉ được rẽ trái (sau giao lộ)",
    "R-301d": "Chỉ được rẽ phải",
    "R-301e": "Chỉ được rẽ trái (trước giao lộ)",
    "R-302a": "Hướng phải đi vòng sang phải",
    "R-302b": "Hướng phải đi vòng sang trái",
    "R-303": "Nơi giao nhau chạy theo vòng xuyến",
    "R-407a": "Đường một chiều",
    "R-409": "Chỗ quay xe",
    "R-425": "Bệnh viện",
    "R-434": "Bến xe buýt",
    "S-509a": "Chiều cao an toàn (biển phụ)",
    "W-201a": "Chỗ ngoặt nguy hiểm vòng trái",
    "W-201b": "Chỗ ngoặt nguy hiểm vòng phải",
    "W-202a": "Nhiều chỗ ngoặt nguy hiểm (trái)",
    "W-202b": "Nhiều chỗ ngoặt nguy hiểm (phải)",
    "W-203b": "Đường bị thu hẹp bên phải",
    "W-203c": "Đường bị thu hẹp bên trái",
    "W-205a": "Đường giao nhau cùng cấp",
    "W-205b": "Đường giao nhau hình chữ T",
    "W-205d": "Đường giao nhau hình chữ Y",
    "W-207a": "Giao nhau với đường không ưu tiên",
    "W-207b": "Giao đường không ưu tiên bên phải",
    "W-207c": "Giao đường không ưu tiên bên trái",
    "W-208": "Giao nhau với đường ưu tiên",
    "W-209": "Giao nhau có tín hiệu đèn",
    "W-210": "Giao với đường sắt có rào chắn",
    "W-219": "Dốc xuống nguy hiểm",
    "W-224": "Đường người đi bộ cắt ngang",
    "W-225": "Trẻ em qua đường",
    "W-227": "Công trường",
    "W-233": "Nguy hiểm khác",
    "W-235": "Đường đôi",
    "W-245a": "Đi chậm",
}


def load_classes(file_path="data/classes.txt", default_classes=None):
    """Đọc danh sách mã lớp từ file, luôn đặt __background__ ở index 0."""
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f.readlines() if line.strip()]
        if names:
            return ["__background__"] + names
    return default_classes if default_classes is not None else ["__background__"]


def format_sign_label(code, include_code=True):
    """Ánh xạ mã biển báo (VD: P-106a) sang tên tiếng Việt dễ hiểu."""
    vi_name = SIGN_NAMES_VI.get(code)
    if not vi_name:
        return code
    return f"{code} - {vi_name}" if include_code else vi_name


def get_unicode_font(size=16, bold=False):
    """Chọn font hệ thống hỗ trợ đầy đủ tiếng Việt có dấu cho Pillow."""
    font_candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in font_candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


DEFAULT_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
]


def _rects_overlap(a, b, pad=2):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _find_non_overlapping_rect(box, rect_w, rect_h, img_w, img_h, placed_rects, det_boxes):
    x1, y1, x2, y2 = box
    step_y = rect_h + 4
    base_x = max(2, min(x1, img_w - rect_w - 2))

    # Tạo danh sách các vị trí Y ưu tiên: ngay trên -> ngay dưới -> dịch dần lên -> dịch dần xuống
    y_candidates = []
    y_up = y1 - rect_h - 4
    y_down = y2 + 4
    if y_up >= 2:
        y_candidates.append(y_up)
    if y_down + rect_h <= img_h - 2:
        y_candidates.append(y_down)

    for k in range(1, 15):
        yu = y1 - rect_h - 4 - k * step_y
        if yu >= 2:
            y_candidates.append(yu)
        yd = y2 + 4 + k * step_y
        if yd + rect_h <= img_h - 2:
            y_candidates.append(yd)

    # Nếu vẫn hết chỗ, quét toàn bộ chiều dọc
    for yy in range(2, max(3, img_h - rect_h - 1), step_y):
        y_candidates.append(yy)

    # Thử cả lệch trái/phải nếu cùng hàng có nhiều biển
    x_candidates = [base_x]
    for dx in (-rect_w // 2, rect_w // 2, -rect_w, rect_w):
        cx = max(2, min(x1 + dx, img_w - rect_w - 2))
        if cx not in x_candidates:
            x_candidates.append(cx)

    # Ưu tiên 1: Không đè nhãn khác và không đè khung biển báo khác
    for cy in y_candidates:
        for cx in x_candidates:
            cand = (cx, cy, cx + rect_w, cy + rect_h)
            if not any(_rects_overlap(cand, r) for r in placed_rects) and not any(_rects_overlap(cand, b, pad=0) for b in det_boxes):
                return cand

    # Ưu tiên 2: Không đè nhãn khác
    for cy in y_candidates:
        for cx in x_candidates:
            cand = (cx, cy, cx + rect_w, cy + rect_h)
            if not any(_rects_overlap(cand, r) for r in placed_rects):
                return cand

    # Fallback cuối cùng: kẹp trong khung ảnh
    cy = max(2, min(y_up if y_up >= 2 else y_down, img_h - rect_h - 2))
    return (base_x, cy, base_x + rect_w, cy + rect_h)


def draw_detections_pil(rgb_image, detections, palette=None, fixed_color=None):
    """Vẽ bounding box và nhãn tiếng Việt có chống đè chữ & chống tràn lề ảnh."""
    if palette is None:
        palette = DEFAULT_PALETTE

    pil_img = Image.fromarray(rgb_image)
    draw = ImageDraw.Draw(pil_img)
    img_h, img_w = rgb_image.shape[:2]

    font_size = max(18, min(32, int(min(img_w, img_h) / 28)))
    box_width = max(3, min(5, int(min(img_w, img_h) / 200)))
    font = get_unicode_font(font_size, bold=True)

    det_boxes = [det["box"] for det in detections]

    # Vẽ toàn bộ khung trước để khung không cắt ngang chữ
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = fixed_color if fixed_color is not None else palette[det["label_id"] % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=box_width)

    # Bước 1: Tính vị trí các nhãn để tránh chồng chéo
    placed_items = []
    placed_rects = []
    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det["box"]
        color = fixed_color if fixed_color is not None else palette[det["label_id"] % len(palette)]
        text = f"#{idx} {det['class_name']} ({det['score']*100:.1f}%)"

        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        rect_w, rect_h = tw + 8, th + 6

        rect = _find_non_overlapping_rect(
            det["box"], rect_w, rect_h, img_w, img_h, placed_rects, det_boxes
        )
        placed_rects.append(rect)
        placed_items.append((det["box"], rect, color, text, tb))

    # Bước 2: Vẽ toàn bộ đường nối trước để đường nối nằm dưới nền nhãn, không bao giờ đè lên chữ
    for (x1, y1, x2, y2), (rx1, ry1, rx2, ry2), color, _, _ in placed_items:
        bx_mid = (x1 + x2) // 2
        rx_mid = max(rx1 + 4, min(rx2 - 4, bx_mid))
        if ry2 < y1 - 2:
            draw.line([(bx_mid, y1), (rx_mid, ry2)], fill=color, width=2)
        elif ry1 > y2 + 2:
            draw.line([(bx_mid, y2), (rx_mid, ry1)], fill=color, width=2)

    # Bước 3: Vẽ nền nhãn và chữ đè lên trên cùng
    for _, (rx1, ry1, rx2, ry2), color, text, tb in placed_items:
        draw.rectangle([rx1, ry1, rx2, ry2], fill=color)
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = (0, 0, 0) if lum > 155 else (255, 255, 255)
        draw.text((rx1 + 4 - tb[0], ry1 + 3 - tb[1]), text, fill=text_color, font=font)

    return np.array(pil_img)
