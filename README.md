# anyname Python ML Service

This repository contains the standalone Python Flask service that provides the ML inference layer for the full‑stack application.

## Quick start (local)

```bash
# Install dependencies
pip install -r requirements.txt

# Run the service
python app.py
```

The service listens on port **8000** (configurable via the `PORT` env var). It exposes a simple health endpoint (`/health`) and the ML inference endpoint (`/predict`).

## Deploy to Railway

1. Create a new Railway project and connect this repository.
2. Railway will detect the `Dockerfile` and build the image.
3. No additional environment variables are required – the service runs out‑of‑the‑box.
4. After the deployment finishes, Railway will give you a public URL, e.g. `https://<generated>.railway.app`.
5. In the **Node.js** backend repository, set the environment variable `PYTHON_SERVICE_URL` to that URL so the two services can communicate.

## Files

- `app.py` – Flask application entry point.
- `requirements.txt` – Python dependencies.
- `Dockerfile` – Multi‑stage Dockerfile for Railway deployment.
- `checker.py` – Helper utilities used by the service (optional).

---
Built with [Cloudroom](https://cloudroom.dev)