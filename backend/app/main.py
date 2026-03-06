from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Any
from urllib import error, request

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from torchvision.models import ViT_B_16_Weights, vit_b_16

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "results" / "best_model.pth"
DATASET_PATH = ROOT_DIR / "dataset" / "Pharmaceutical and Biomedical Waste (PBW)"
ACTUATOR_WEBHOOK_URL = os.getenv("ACTUATOR_WEBHOOK_URL", "").strip()
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

DEFAULT_BIN_NAME = "General Bin"
BIN_BY_LABEL = {
    "(BT) Body Tissue or Organ": "Yellow Bin",
    "(OW) Organic wastes": "Yellow Bin",
    "(PE) Plastic equipment-packaging": "Red Bin",
    "Gauze": "Red Bin",
    "Gloves": "Red Bin",
    "Mask": "Red Bin",
    "(SN) Syringe needles": "White Bin (Sharps)",
    "Syringe": "White Bin (Sharps)",
    "Tweezers": "White Bin (Sharps)",
    "(GE) Glass equipment-packaging 551": "Blue Bin",
    "(ME) Metal equipment -packaging": "Blue Bin",
    "(PP) Paper equipment-packaging": "Blue Bin",
}


@dataclass
class InferenceArtifacts:
    class_names: list[str]
    model: torch.nn.Module
    transform: Any
    device: torch.device


def discover_class_names(dataset_path: Path) -> list[str]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    class_names = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
    if not class_names:
        raise ValueError(f"No class directories found in: {dataset_path}")

    return class_names


def build_model(num_classes: int, device: torch.device) -> torch.nn.Module:
    model = vit_b_16(weights=None)
    model.heads = torch.nn.Sequential(
        OrderedDict(
            [
                (
                    "head",
                    torch.nn.Linear(in_features=768, out_features=num_classes),
                )
            ]
        )
    )

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def create_artifacts() -> InferenceArtifacts:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    class_names = discover_class_names(DATASET_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = ViT_B_16_Weights.DEFAULT
    transform = weights.transforms()
    model = build_model(num_classes=len(class_names), device=device)

    return InferenceArtifacts(
        class_names=class_names,
        model=model,
        transform=transform,
        device=device,
    )


def resolve_bin(label: str) -> str:
    return BIN_BY_LABEL.get(label, DEFAULT_BIN_NAME)


def trigger_actuator(payload: dict[str, Any]) -> dict[str, Any]:
    if not ACTUATOR_WEBHOOK_URL:
        return {"status": "skipped", "reason": "ACTUATOR_WEBHOOK_URL not configured"}

    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        ACTUATOR_WEBHOOK_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=2) as response:
            return {"status": "triggered", "http_status": int(response.status)}
    except error.URLError as exc:
        return {"status": "error", "reason": str(exc.reason)}
    except Exception as exc:  # pragma: no cover - defensive path
        return {"status": "error", "reason": str(exc)}


app = FastAPI(title="Medical Waste ViT API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
    app.state.artifacts = create_artifacts()


@app.get("/health")
def health() -> dict[str, Any]:
    artifacts: InferenceArtifacts = app.state.artifacts
    return {
        "status": "ok",
        "device": str(artifacts.device),
        "classes": len(artifacts.class_names),
        "model_path": str(MODEL_PATH),
        "actuator_webhook_configured": bool(ACTUATOR_WEBHOOK_URL),
    }


@app.get("/labels")
def labels() -> dict[str, list[str]]:
    artifacts: InferenceArtifacts = app.state.artifacts
    return {"labels": artifacts.class_names}


@app.get("/bins")
def bins() -> dict[str, Any]:
    artifacts: InferenceArtifacts = app.state.artifacts

    grouped: dict[str, list[str]] = {}
    mapping = []
    for label in artifacts.class_names:
        bin_name = resolve_bin(label)
        grouped.setdefault(bin_name, []).append(label)
        mapping.append({"label": label, "bin": bin_name})

    return {
        "default_bin": DEFAULT_BIN_NAME,
        "mapping": mapping,
        "grouped": grouped,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    trigger_hardware: bool = Form(False),
) -> dict[str, Any]:
    artifacts: InferenceArtifacts = app.state.artifacts

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file name provided")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file") from None

    tensor = artifacts.transform(image).unsqueeze(0).to(artifacts.device)

    with torch.inference_mode():
        logits = artifacts.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    pred_idx = int(torch.argmax(probs).item())
    pred_label = artifacts.class_names[pred_idx]
    pred_conf = float(probs[pred_idx].item())
    pred_bin = resolve_bin(pred_label)

    probability_items = [
        {
            "label": label,
            "probability": float(probs[idx].item()),
            "bin": resolve_bin(label),
        }
        for idx, label in enumerate(artifacts.class_names)
    ]
    probability_items.sort(key=lambda x: x["probability"], reverse=True)

    hardware = {"status": "skipped", "reason": "not requested"}
    if trigger_hardware:
        hardware = trigger_actuator(
            {
                "bin": pred_bin,
                "predicted_label": pred_label,
                "confidence": pred_conf,
            }
        )

    return {
        "predicted_label": pred_label,
        "confidence": pred_conf,
        "recommended_bin": pred_bin,
        "probabilities": probability_items,
        "hardware": hardware,
    }
