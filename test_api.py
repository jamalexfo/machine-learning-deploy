import requests
import json

BASE_URL = "http://localhost:5000"

def test_health():
    print("=== Testing Health Endpoint ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")

def test_single_prediction():
    print("=== Testing Single Prediction ===")
    data = {
        "age": 35,
        "income": 55000,
        "city": "A",
        "gender": "M"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {response.status_code}")
    print(f"Request: {json.dumps(data, indent=2)}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_batch_prediction():
    print("=== Testing Batch Prediction ===")
    data = [
        {"age": 35, "income": 55000, "city": "A", "gender": "M"},
        {"age": 45, "income": 75000, "city": "B", "gender": "F"},
        {"age": 28, "income": 45000, "city": "C", "gender": "M"}
    ]
    
    response = requests.post(f"{BASE_URL}/predict_batch", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

if __name__ == "__main__":
    try:
        test_health()
        test_single_prediction()
        test_batch_prediction()
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API. Make sure the server is running.")
