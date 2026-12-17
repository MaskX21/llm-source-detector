# Name That LLM — FastAPI Web App

## Contents
- `data/train.csv`: provided competition training data.
- `backend/train_model.py`: trains the browser demo classifier.
- `backend/main.py`: FastAPI API (`/api/health`, `/api/predict`, `/api/predict/batch`).
- `frontend/`: responsive browser interface.
- `requirements.txt`: Python dependencies.

## Run locally
From this project directory:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python backend/train_model.py
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000`. API documentation: `http://127.0.0.1:8000/docs`.

## Notes
This is a separate browser-demo model, trained on all labelled rows. It is not yet the final competition model. `relative_score` is calculated from LinearSVC decision values and is not a calibrated probability or proof of authorship. The app also supports CSV upload with a `text` column.

This package is configured for local execution. It has not been deployed to a public URL.
