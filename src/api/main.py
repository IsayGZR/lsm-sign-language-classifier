import io
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms

from src.models.architectures import get_model

app = FastAPI(
    title="LSM Sign Language Classifier",
    description="API para clasificar señas de la Lengua de Señas Mexicana (LSM)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales
model = None
class_names = None
device = torch.device("cpu")

# Transform para inferencia
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.on_event("startup")
async def load_model():
    """Carga el modelo al iniciar la API."""
    global model, class_names
    import json
    import os

    config_path = "models/config.json"

    if not os.path.exists(config_path):
        print("ADVERTENCIA: No se encontró config.json. Esperando modelo...")
        return

    with open(config_path, "r") as f:
        config = json.load(f)

    class_names = config["class_names"]
    model_name = config["model_name"]
    model_path = config["model_path"]

    from src.models.architectures import get_model_no_weights
    model = get_model_no_weights(model_name, num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Modelo '{model_name}' cargado con {len(class_names)} clases")


@app.get("/")
async def root():
    return {
        "message": "LSM Sign Language Classifier API",
        "status": "running",
        "model_loaded": model is not None
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/classes")
async def get_classes():
    if class_names is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    return {"classes": class_names, "num_classes": len(class_names)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predice la letra de la seña en la imagen."""

    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        input_tensor = inference_transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = class_names[predicted.item()]
        confidence_value = confidence.item()

        # Top 3 predicciones
        top3_probs, top3_indices = torch.topk(probabilities, 3, dim=1)
        top3 = [
            {"letter": class_names[idx.item()], "confidence": round(prob.item(), 4)}
            for prob, idx in zip(top3_probs[0], top3_indices[0])
        ]

        return {
            "prediction": predicted_class,
            "confidence": round(confidence_value, 4),
            "top_3": top3
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")