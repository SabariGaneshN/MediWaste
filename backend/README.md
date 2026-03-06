# Backend

FastAPI service for ViT inference, bin routing, and optional hardware webhook trigger.

## Run

```powershell
uv venv
.\.venv\Scripts\activate
uv sync
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Endpoints

- `GET /health`
- `GET /labels`
- `GET /bins`
- `POST /predict`
  - multipart field: `file`
  - optional multipart field: `trigger_hardware=true|false`

## Hardware webhook (optional)

If configured, backend sends a JSON payload to actuator service:

```powershell
$env:ACTUATOR_WEBHOOK_URL="http://<gateway>/actuate"
```

Payload fields:
- `predicted_label`
- `confidence`
- `bin`
