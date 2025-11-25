from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="Random Forest Classification API", version="1.0.0")

# ============================================
# TRAIN MODEL ON STARTUP
# ============================================
def train_model():
    rng = np.random.default_rng(42)
    n = 500
    
    df = pd.DataFrame({
        "age": rng.normal(40, 12, n),
        "income": rng.normal(60000, 25000, n),
        "city": rng.choice(["A", "B", "C"], n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n)
    })
    
    df.loc[df.sample(frac=0.1).index, "income"] = np.nan
    df.loc[df.sample(frac=0.05).index, "city"] = np.nan
    
    X = df.drop(columns="target")
    y = df["target"]
    
    num_cols = ["age", "income"]
    cat_cols = ["city", "gender"]
    
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols)
    ])
    
    model = Pipeline([
        ("preprocess", preprocessor),
        ("rf", RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42))
    ])
    
    model.fit(X, y)
    return model

# Train model on startup
model = train_model()
print("✓ Model trained and ready!")

# ============================================
# PYDANTIC MODELS - kelas Python untuk parsing data, validasi, dan serialisasi
# ============================================
class PredictionInput(BaseModel):
    age: float = Field(..., description="Age of the person")
    income: float = Field(..., description="Income amount")
    city: str = Field(..., description="City code (A, B, or C)")
    gender: str = Field(..., description="Gender (M or F)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "income": 55000,
                "city": "A",
                "gender": "M"
            }
        }

class PredictionOutput(BaseModel):
    prediction: int
    probability: dict

class BatchPredictionOutput(BaseModel):
    results: List[dict]

# ============================================
# ENDPOINTS
# ============================================
@app.get("/")
def home():
    return {
        "message": "Random Forest Classification API (FastAPI)",
        "docs": "/docs",
        "endpoints": {
            "/predict": "POST - Make single prediction",
            "/predict_batch": "POST - Make batch predictions",
            "/health": "GET - Check API health"
        }
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    try:
        df = pd.DataFrame([data.dict()])
        
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0].tolist()
        
        return {
            "prediction": int(prediction),
            "probability": {
                "class_0": probability[0],
                "class_1": probability[1]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_batch", response_model=BatchPredictionOutput)
def predict_batch(data: List[PredictionInput]):
    try:
        df = pd.DataFrame([item.dict() for item in data])
        
        predictions = model.predict(df).tolist()
        probabilities = model.predict_proba(df).tolist()
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                "index": i,
                "prediction": int(pred),
                "probability": {
                    "class_0": prob[0],
                    "class_1": prob[1]
                }
            })
        
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
