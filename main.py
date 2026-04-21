from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import joblib
import numpy as np
import os

# Initialize the API
app = FastAPI(title="Multimodal Customer Intelligence Engine", version="1.0")

# Load our saved ML artifacts when the server starts
# We use __file__ to ensure the paths work no matter where you run the script from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = tf.keras.models.load_model(os.path.join(BASE_DIR, 'multimodal_churn_model.keras'))
tfidf = joblib.load(os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl'))

# Define what a standard JSON request from the frontend should look like
class CustomerData(BaseModel):
    delivery_time_days: int
    days_late: int
    review_text: str

@app.post("/predict_churn")
def predict_churn(data: CustomerData):
    """
    Takes shipping math and a text review, and returns a churn prediction.
    """
    # 1. Process the Tabular Math Data
    math_input = np.array([[data.delivery_time_days, data.days_late]])
    
    # 2. Process the NLP Text Data
    # We use transform() instead of fit_transform() because we only want words the AI already knows
    text_input = tfidf.transform([data.review_text]).toarray()
    
    # 3. Feed both inputs into the dual-branch neural network
    prediction = model.predict([math_input, text_input])
    
    # 4. Extract the probability (e.g., 0.85)
    churn_probability = float(prediction[0][0])
    
    # 5. Return a clean JSON response to the frontend
    return {
        "is_churn_risk": bool(churn_probability > 0.5),
        "churn_probability": round(churn_probability, 4),
        "message": "Send $10 Apology Discount" if churn_probability > 0.5 else "Customer is Stable"
    }