import torch.nn as nn
from torchvision import models


def get_resnet50(num_classes, freeze_backbone=True):
    """ResNet50 con transfer learning."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    )
    return model


def get_efficientnet(num_classes, freeze_backbone=True):
    """EfficientNet-B0 con transfer learning."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.classifier[1].in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    )
    return model


def get_mobilenet(num_classes, freeze_backbone=True):
    """MobileNetV3-Small con transfer learning."""
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Linear(model.classifier[0].in_features, 512),
        nn.Hardswish(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    return model


def get_model(model_name, num_classes, freeze_backbone=True):
    """Factory para obtener el modelo por nombre."""
    models_dict = {
        'resnet50': get_resnet50,
        'efficientnet': get_efficientnet,
        'mobilenet': get_mobilenet
    }

    if model_name not in models_dict:
        raise ValueError(f"Modelo '{model_name}' no soportado. Opciones: {list(models_dict.keys())}")

    return models_dict[model_name](num_classes, freeze_backbone)


def get_model_no_weights(model_name, num_classes):
    """Crea el modelo SIN descargar pesos preentrenados (para inferencia)."""
    import torchvision.models as m

    if model_name == 'resnet50':
        model = m.resnet50(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(model.fc.in_features, 512),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, num_classes)
        )
    elif model_name == 'efficientnet':
        model = m.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, 512),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, num_classes)
        )
    elif model_name == 'mobilenet':
        model = m.mobilenet_v3_small(weights=None)
        model.classifier = nn.Sequential(
            nn.Linear(model.classifier[0].in_features, 512),
            nn.Hardswish(), nn.Dropout(0.3), nn.Linear(512, num_classes)
        )
    else:
        raise ValueError(f"Modelo '{model_name}' no soportado")

    return model