# MEDIWASTE - End-to-End ViT Web App

This project serves your trained Vision Transformer classifier (`results/best_model.pth`) through a FastAPI backend and a React frontend.

The backend reproduces your notebook inference flow:
- `vit_b_16` architecture
- `ViT_B_16_Weights.DEFAULT.transforms()` preprocessing
- output head size based on sorted dataset class folders
- softmax probabilities + top class prediction
- bin routing (`recommended_bin`) for segregation

## Project structure

- `backend/` FastAPI inference API
- `frontend/` React (Vite) web UI
- `results/best_model.pth` trained checkpoint
- `dataset/Pharmaceutical and Biomedical Waste (PBW)` class folders

## 1) Backend setup (uv)

Open a terminal at project root and run:

```powershell
cd backend
uv venv
.\.venv\Scripts\activate
uv sync
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend API:
- `GET /health`
- `GET /labels`
- `GET /bins`
- `POST /predict` (multipart form with `file`, optional `trigger_hardware=true`)

## 2) Frontend setup

In a second terminal:

```powershell
cd frontend
copy .env.example .env
npm install
npm run dev
```

Frontend URL:
- `http://127.0.0.1:5173`

## 3) Prediction flow

1. Upload an image in the web UI.
2. Or switch to `Live Camera`, start camera, and classify current frame (manual or auto mode).
3. Frontend sends image/frame to `POST /predict`.
3. Backend returns:
   - `predicted_label`
   - `confidence`
   - `recommended_bin`
   - `probabilities` for all classes
4. UI shows class, confidence bars, recommended bin, and running bin counts for session.

## 4) Optional physical segregation (hardware)

If you have bin actuators (Arduino/PLC/microcontroller) exposed via HTTP:

1. Set env var before starting backend:

```powershell
$env:ACTUATOR_WEBHOOK_URL="http://<your-device-or-gateway>/actuate"
```

2. In UI, enable `Trigger hardware webhook after prediction`.
3. Each prediction posts JSON to the webhook with predicted label, confidence, and bin.

## Notes

- Keep `results/best_model.pth` and dataset folder names unchanged for exact label mapping.
- Class order is auto-discovered as `sorted(os.listdir(dataset_path))`, matching notebook logic.
- Current bin mapping is implemented in `backend/app/main.py` and can be customized.
