# anyname Python ML Service

This repository contains the standalone Python Flask service that provides the ML inference layer for the full‑stack application.

## Quick start (local)

```shell
# Install dependencies
pip install -r requirements.txt

# Run the service
python app.py
```

## Tests

Run the Python service regression suite independently from the Node.js repository:

```shell
python -m unittest discover -s tests -v
```

## Environment Variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `PORT` | ❌ | `8000` | Port the service listens on |
| `PYTHON_SERVICE_API_KEY` | ✅ | none | Shared secret for Node.js backend auth. Must match the value set on the Node backend. |
| `CORS_ORIGINS` | ❌ | none | Comma-separated list of allowed CORS origins (e.g. `https://backend.railway.app`). If unset, CORS is restricted to no origins. |

## Deploy to Railway

1. Create a new Railway project and connect this repository.
2. Railway will detect the `Dockerfile` and build the image.
3. Set these environment variables in Railway (Settings → Variables):
   - `PYTHON_SERVICE_API_KEY` — generate with `openssl rand -hex 32`
   - `CORS_ORIGINS` — your Node backend URL (e.g. `https://your-backend.railway.app`)
4. After the deployment finishes, Railway will give you a public URL, e.g. `https://<generated>.railway.app`.
5. In the **Node.js** backend repository, set the environment variable `PYTHON_SERVICE_URL` to that URL so the two services can communicate.

## Files

- `app.py` – Flask application entry point.
- `requirements.txt` – Python dependencies.
- `Dockerfile` – Multi‑stage Dockerfile for Railway deployment.
- `checker.py` – Helper utilities used by the service (optional).

---

Built with [Cloudroom](https://cloudroom.dev)
