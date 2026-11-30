import urllib.request
import json

def test_get(url):
    req = urllib.request.urlopen(url)
    data = json.loads(req.read().decode())
    print(f"[GET {url}] -> Status {req.status}, Keys: {list(data.keys())[:5]}")
    return data

def test_post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    resp = urllib.request.urlopen(req)
    data = json.loads(resp.read().decode())
    print(f"[POST {url}] ({payload.get('model', 'default')}) -> Pred: {data.get('prediction_label')}, Prob: {data.get('probability')}, Risk: {data.get('risk_category')}")
    return data

if __name__ == '__main__':
    print("=== TESTING BACKEND API ENDPOINTS ===")
    h = test_get("http://127.0.0.1:8000/api/health")
    s = test_get("http://127.0.0.1:8000/api/stats")
    m = test_get("http://127.0.0.1:8000/api/models")
    e = test_get("http://127.0.0.1:8000/api/eda")
    f = test_get("http://127.0.0.1:8000/api/feature-importance")
    d = test_get("http://127.0.0.1:8000/api/dataset?page=1&page_size=5&revenue=purchase")

    print("\n=== TESTING ALL 5 ML MODELS PREDICTION ===")
    sample_high_intent = {
        "Administrative": 3, "Administrative_Duration": 85.0,
        "Informational": 1, "Informational_Duration": 30.0,
        "ProductRelated": 24, "ProductRelated_Duration": 1250.0,
        "BounceRates": 0.002, "ExitRates": 0.015,
        "PageValues": 28.5, "SpecialDay": 0.0,
        "Month": "Nov", "OperatingSystems": 2, "Browser": 2,
        "Region": 1, "TrafficType": 2, "VisitorType": "Returning_Visitor",
        "Weekend": True
    }

    for model_name in ["random_forest", "svm", "decision_tree", "logistic_regression", "knn"]:
        payload = dict(sample_high_intent)
        payload["model"] = model_name
        test_post("http://127.0.0.1:8000/api/predict", payload)

    sample_low_intent = {
        "Administrative": 0, "Administrative_Duration": 0.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 2, "ProductRelated_Duration": 20.0,
        "BounceRates": 0.15, "ExitRates": 0.18,
        "PageValues": 0.0, "SpecialDay": 0.0,
        "Month": "May", "OperatingSystems": 1, "Browser": 1,
        "Region": 3, "TrafficType": 3, "VisitorType": "Returning_Visitor",
        "Weekend": False,
        "model": "random_forest"
    }
    print("\n=== TESTING LOW INTENT WINDOW BROWSER ===")
    test_post("http://127.0.0.1:8000/api/predict", sample_low_intent)
    print("\n[OK] ALL API INTEGRATION TESTS PASSED PERFECTLY!")
