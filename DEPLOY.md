# Deployment

Backend on Render (free web service), frontend on Vercel (Hobby plan). Provider limits change, so check their current pages.

## Backend on Render

New > Web Service, pick the repository, then:

| Setting | Value |
|---|---|
| Language | Python 3 |
| Root Directory | `backend` |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180 app:app` |
| Instance Type | Free |

Environment variables:

| Key | Value |
|---|---|
| PYTHON_VERSION | 3.12.8 |
| MAX_IMAGE_PIXELS | 16000000 |
| MAX_STORED_ANALYSES | 10 |
| MALLOC_ARENA_MAX | 2 |
| MALLOC_MMAP_THRESHOLD_ | 131072 |
| MALLOC_TRIM_THRESHOLD_ | 131072 |
| ALLOWED_ORIGINS | your Vercel URL, without a trailing slash |

The three `MALLOC` settings make Linux return memory after each image. Check the deployment at `/api/health`.

## Frontend on Vercel

Import the repository, set Root Directory to `frontend` (Vite), add `VITE_API_URL` with the Render URL (no trailing slash) and deploy. The value is read at build time, so redeploy after changing it.

## What to expect

- The free backend sleeps after about 15 minutes without traffic and takes about a minute to wake. Open the site before a demo.
- It has 0.1 CPU, so analysis is slow.
- Its disk is temporary. History is kept in the visitor's browser.
