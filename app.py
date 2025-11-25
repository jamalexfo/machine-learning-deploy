from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return jsonify({
        "message": "Random Forest Classification API",
        "endpoints": {
            "/predict": "POST - Make single prediction",
            "/predict_batch": "POST - Make batch predictions",
            "/health": "GET - Check API health"
        }
    })

@app.route("/health")
def health():
    return jsonify({"status": "healthy"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        
        # Validate input
        required_fields = ["age", "income", "city", "gender"]
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400
        
        # Create DataFrame
        df = pd.DataFrame([data])
        
        # Predict
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0].tolist()
        
        return jsonify({
            "prediction": int(prediction),
            "probability": {
                "class_0": probability[0],
                "class_1": probability[1]
            }
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    try:
        data = request.get_json()
        
        if not isinstance(data, list):
            return jsonify({"error": "Input must be a list of records"}), 400
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Validate columns
        required_fields = ["age", "income", "city", "gender"]
        missing_fields = [f for f in required_fields if f not in df.columns]
        if missing_fields:
            return jsonify({"error": f"Missing fields: {missing_fields}"}), 400
        
        # Predict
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
        
        return jsonify({"results": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/shutdown', methods=['GET'])
def shutdown_server():
    os.kill(os.getpid(), signal.SIGINT)
    return jsonify({"message": "Server shutting down..."})

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
