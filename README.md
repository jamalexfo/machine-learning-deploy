# Random Forest Classification API

API deployment untuk model Random Forest dengan Flask dan FastAPI.

## Pilihan API

### 1. Flask API (dengan Pickle)
- File: `app.py`
- Port: 5000
- Menggunakan model yang disimpan di `model.pkl`

### 2. FastAPI (tanpa Pickle)
- File: `app_fastapi.py`
- Port: 8000
- Model di-train otomatis saat startup
- Auto-generated documentation di `/docs`

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

### Opsi A: Flask API (dengan Pickle)

2. Train dan save model:
```bash
python train_model.py
```

3. Jalankan Flask API:
```bash
python app.py
```

API akan berjalan di `http://localhost:5000`

4. Test Flask API:
```bash
python test_api.py
```

### Opsi B: FastAPI (tanpa Pickle)

2. Jalankan FastAPI:
```bash
python app_fastapi.py
```

API akan berjalan di `http://localhost:8000`

3. Test FastAPI:
```bash
python test_fastapi.py
```

## Endpoints

### GET /
Informasi API dan daftar endpoints

### GET /health
Health check endpoint

### POST /predict
Prediksi single record

**Request Body:**
```json
{
  "age": 35,
  "income": 55000,
  "city": "A",
  "gender": "M"
}
```

**Response:**
```json
{
  "prediction": 1,
  "probability": {
    "class_0": 0.35,
    "class_1": 0.65
  }
}
```

### POST /predict_batch
Prediksi multiple records

**Request Body:**
```json
[
  {"age": 35, "income": 55000, "city": "A", "gender": "M"},
  {"age": 45, "income": 75000, "city": "B", "gender": "F"}
]
```

**Response:**
```json
{
  "results": [
    {
      "index": 0,
      "prediction": 1,
      "probability": {"class_0": 0.35, "class_1": 0.65}
    },
    {
      "index": 1,
      "prediction": 0,
      "probability": {"class_0": 0.72, "class_1": 0.28}
    }
  ]
}
```

## Testing

Jalankan test script:
```bash
python test_api.py
```

## Files

- `train_model.py` - Script untuk training dan save model (untuk Flask)
- `app.py` - Flask API server (port 5000, menggunakan pickle)
- `app_fastapi.py` - FastAPI server (port 8000, tanpa pickle)
- `model.pkl` - Trained model (generated setelah running train_model.py)
- `test_api.py` - Script untuk testing Flask API
- `test_fastapi.py` - Script untuk testing FastAPI
- `requirements.txt` - Python dependencies

## Perbandingan

| Feature | Flask | FastAPI |
|---------|-------|---------|
| Port | 5000 | 8000 |
| Model Storage | Pickle file | In-memory (trained on startup) |
| Documentation | Manual | Auto-generated (/docs) |
| Validation | Manual | Automatic (Pydantic) |
| Performance | Good | Faster |
| Async Support | No | Yes |
