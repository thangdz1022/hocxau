# src/model_rcnn.py
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def create_faster_rcnn_model(num_classes, pretrained=True, min_size=640, max_size=640):
    """
    num_classes: Số lượng loại biển báo + 1 (lớp 0 là background)
    """
    if pretrained:
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=min_size, max_size=max_size)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=min_size, max_size=max_size)

    # Thay thế phần đầu phân loại (Box Predictor) cho phù hợp số lớp biển báo
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model