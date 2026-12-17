from pathlib import Path
import io, math
import joblib
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model.joblib'
FRONTEND_DIR = BASE_DIR.parent / 'frontend'
app = FastAPI(title='Name That LLM API', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=False,
                   allow_methods=['*'], allow_headers=['*'])
bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class PredictRequest(BaseModel):
    text: str = Field(min_length=20, max_length=100000)

def require_model():
    if bundle is None:
        raise HTTPException(status_code=503, detail='Model not trained. Run: python backend/train_model.py')
    return bundle

def predict_one(text: str):
    b = require_model()
    scores = b['model'].decision_function(b['features'].transform([text]))[0]
    classes = list(b['model'].classes_)
    order = scores.argsort()[::-1][:3]
    shifted = scores[order] - scores[order].max()
    exps = [math.exp(float(x)) for x in shifted]
    total = sum(exps) or 1.0
    rel = [x / total for x in exps]
    return {'prediction': classes[int(order[0])], 'relative_score': round(float(rel[0]), 4),
            'top_predictions': [{'model': classes[int(i)], 'relative_score': round(float(s), 4)}
                                for i, s in zip(order, rel)],
            'word_count': len(text.split()), 'character_count': len(text),
            'model_version': b.get('model_name', 'unknown')}

@app.get('/api/health')
def health():
    return {'status': 'ok', 'model_loaded': bundle is not None,
            'message': 'Ready' if bundle else 'Train model first'}

@app.post('/api/predict')
def predict(req: PredictRequest):
    return predict_one(req.text)

@app.post('/api/predict/batch')
async def predict_batch(file: UploadFile = File(...)):
    if not (file.filename or '').lower().endswith('.csv'):
        raise HTTPException(status_code=400, detail='Upload a CSV file.')
    raw = await file.read()
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'Could not read CSV: {exc}')
    if 'text' not in frame.columns:
        raise HTTPException(status_code=400, detail="CSV must contain a 'text' column.")
    results = [predict_one(str(x)) for x in frame['text'].fillna('')]
    out = frame.copy()
    out['predicted_model'] = [r['prediction'] for r in results]
    out['relative_score'] = [r['relative_score'] for r in results]
    return {'rows': len(out), 'results': out.to_dict(orient='records')}

app.mount('/', StaticFiles(directory=str(FRONTEND_DIR), html=True), name='frontend')
