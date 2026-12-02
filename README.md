# Druk Dishes: Bhutanese Food Recognition

CSA301 Deep Learning project, Gyalpozhing College of Information Technology.
Pelgye Dorji · Karma Subba · Tshering Dema · Dorji Choden

A web app where a user signs in, photographs a Bhutanese dish and gets the dish name with a
confidence score. Every scan is kept in the user's history, where they can mark it right or wrong.
Scans are answered by the trained model: an ensemble of two MobileNetV2 and two EfficientNetB0
networks that recognises 15 dishes (81.6% top-1 and 94.3% top-3 accuracy on held-out test photos;
see `model/`). It runs in its own Docker container, the **model service**. Without it, a clearly
labelled **placeholder predictor** answers so the rest of the app can still be used.

## What's in the repo

```
backend/            FastAPI + SQLAlchemy + Alembic (Python)
  app/api/routes/   auth, users, predict/history, feedback, stats, dishes
  app/services/     predictor.py  calls the model service (or the placeholder)
                    images.py     upload checks, re-encoding, thumbnails
                    dishes.py     the 15 dish classes the model knows
  alembic/          database migrations
  scripts/seed.py   creates the demo account
  tests/            API tests (run on SQLite, no database server needed)
frontend/           React + Vite + TypeScript + Tailwind CSS
model/              notebooks, saved models, and serve/ (the model service)
dataset/            local dataset (not committed)
docker-compose.yml  PostgreSQL 17 and the model service
.env.example        every setting, documented
```

## Run it

Needs Node 22+, Python 3.12+, and Docker Desktop (for PostgreSQL).

```bash
cp .env.example .env            # then set POSTGRES_PASSWORD, JWT_SECRET, SEED_USER_PASSWORD
docker compose up -d db model
```

The first `docker compose up` builds the model service image (about 2 GB, a few minutes). The
service needs `model/saved_models/final_model.keras`, which is stored with Git LFS: install Git LFS
before cloning, or run `git lfs pull` if the file is only a few hundred bytes. It takes about 20 seconds to load the model and is ready when
`docker compose ps` shows it as healthy.

If port 5432 is already taken (another project's Postgres), set `POSTGRES_PORT` to a free port and
use the same port in `DATABASE_URL`. Keep `127.0.0.1` in `DATABASE_URL`: `localhost` tries IPv6
first, and the container only listens on IPv4, so connections stall. The URL uses the pure-Python
`pg8000` driver (`postgresql+pg8000://`) because Windows Smart App Control blocks the compiled
DLLs that `psycopg` needs.

Backend (from `backend/`):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt      # macOS/Linux: .venv/bin/python
.venv/Scripts/python -m alembic upgrade head
.venv/Scripts/python -m scripts.seed
.venv/Scripts/python -m uvicorn app.main:app --reload --port 8000
```

Frontend (from `frontend/`):

```bash
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev server forwards `/api` to the backend, so the session
cookie stays on one origin. API docs: http://localhost:8000/api/docs.

**Accounts** (both created by `python -m scripts.seed`, which also resets their names and passwords
to the values in `.env`):

| Role  | Email               | Password in `.env`    | Sees                                     |
| ----- | ------------------- | --------------------- | ---------------------------------------- |
| User  | `demo@druklens.bt`  | `SEED_USER_PASSWORD`  | Their own scans, history and insights    |
| Admin | `admin@druklens.bt` | `SEED_ADMIN_PASSWORD` | Also every user, every scan and all feedback, with a CSV export |

The admin role can only be granted by the seed script or directly in the database, never through
the API. Admin views are read-only: an admin can't change or delete anyone else's scans or answers.

**Without Docker:** set `DATABASE_URL=sqlite:///./preview.db` for the backend commands above to
try the app on SQLite. The project's database is PostgreSQL; use SQLite only for a quick look.

## Tests

```bash
cd backend && .venv/Scripts/python -m pytest -q
cd frontend && npx tsc -b && npx eslint src
```

## The trained model

The backend can't import TensorFlow (its Python is newer than TensorFlow supports, and on Windows
Smart App Control blocks TensorFlow's DLLs), so the model runs in the **model service**
(`model/serve/`, the `model` service in `docker-compose.yml`) on `127.0.0.1:8501`:

1. The backend validates and decodes the upload as before, shrinks it to at most 512 px (LANCZOS,
   exactly as notebook 1 shrank the training photos) and sends the raw RGB pixels.
2. The model service resizes them to 256 x 256 with the same bilinear resize used in training, runs
   `final_model.keras` and returns all 15 class probabilities with their class names.
3. The backend checks the reply (known dishes only, valid probabilities) and keeps the top three.

`MODEL_URL` in `.env` turns it on; leave it empty for the placeholder. If the model service is
down, scans fail with "The recognition model isn't available right now" and nothing is stored; the
app never falls back to made-up answers. `GET /api/health` shows the served model (`null` while the
service is unreachable). To deploy a retrained model, overwrite `model/saved_models/` and run
`docker compose restart model`; the service reads the model name, class order and input size from
`model_info.json`.

Below `CONFIDENCE_THRESHOLD` (0.6 by default) the app says it isn't sure and asks for another photo.
Feedback is stored, but it does not retrain the model by itself.

## Security notes

- Passwords: bcrypt (cost 12), 8 to 72 bytes, a small common-password blocklist. Swap in a full
  top-10k list before any real deployment.
- Sessions: a signed JWT in an httpOnly, `SameSite=Strict` cookie scoped to `/api`. Logout and
  password changes revoke every earlier token. Set `COOKIE_SECURE=true` when serving over HTTPS.
- CSRF: cookie-authenticated writes must carry `X-Requested-With: fetch`; CORS allows only
  `CORS_ORIGINS`.
- Login is rate limited (5 per minute per IP and email); registration 10 per hour per IP. The
  limiter is in memory, so it is per process.
- Uploads: the bytes must decode as JPEG, PNG or WebP under 5 MB and 40 megapixels; each image is
  re-encoded (dropping EXIF/GPS data) and saved under a random name. Images are served only to their
  owner and to admins.
- Every history, feedback and image query is scoped to the signed-in user; other users' ids return 404.
- Model service: published on `127.0.0.1` only, never parses image files (it receives raw pixels of
  a fixed, checked size from the backend), loads the model in Keras safe mode from a read-only mount,
  and runs as a non-root user. The backend treats its replies as untrusted and fails closed (503)
  when it is down or answers with anything unexpected.

