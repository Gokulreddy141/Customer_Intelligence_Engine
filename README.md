# 🧠 Multimodal Customer Intelligence Engine

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-Production-009688.svg)
![Status](https://img.shields.io/badge/Status-Deployed-success.svg)

## 📌 Overview
This repository contains an end-to-end **Multimodal Deep Learning System** designed to predict e-commerce customer churn. 

Traditional churn models rely strictly on tabular transaction data, often missing the critical human context of *why* a customer is leaving. This engine solves that by utilizing a **Dual-Branch Neural Network architecture** that simultaneously processes structured shipping metrics (Math) and unstructured semantic text reviews (NLP) to generate highly accurate, contextual churn probabilities.

The final model is deployed as a production-ready **REST API** using FastAPI, enabling seamless integration into frontend web applications or automated business logic systems.

---

## 🏗️ The Architecture: "Dual-Brain" Deep Learning

Instead of flattening all features into a single matrix, this system utilizes the **Keras Functional API** to process different data types natively before fusion:

1. **The Tabular Branch:** Ingests numerical logistics data (e.g., `delivery_time_days`, `days_late`) to calculate logistical friction.
2. **The NLP Branch:** Ingests raw customer text reviews via TF-IDF vectorization (1000-dimensional semantic space) to capture sentiment and context.
3. **The Fusion Layer:** Concatenates the latent representations of both branches, passing them through deep dense layers with dropout regularization to output a final `sigmoid` churn probability.

---

## 📈 Performance & Business Impact

The multimodal approach dramatically outperformed traditional classical machine learning baselines by proving that numbers alone do not tell the whole story.

| Model Iteration | Architecture | Class 1 Recall (Caught Churn) | Class 1 Precision | Overall Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **V1: Baseline** | Random Forest (Math Only) | 39% | 42% | 85% |
| **V2: Multimodal** | Random Forest (Math + NLP) | 82% | 56% | 89% |
| **V3: Final Engine** | **Deep Learning (Dual-Branch)** | **79%** | **69%** | **93%** |

* **Business Insight:** While V2 caught slightly more churners, it suffered from a high False Positive rate (low precision). The final **V3 Neural Network is surgical**—it successfully identifies 79% of furious customers while significantly reducing false positives. In a real-world scenario, this prevents the business from needlessly giving away apology discounts to stable customers, saving revenue while protecting brand loyalty.

---

## 🛠️ Tech Stack & Tools

* **Data Engineering:** `Pandas`, `NumPy` (Handled 100,000+ relational database rows from the Olist Dataset).
* **Classical ML:** `Scikit-Learn` (Random Forest, TF-IDF Vectorization).
* **Deep Learning:** `TensorFlow`, `Keras` (Custom Functional API architecture, early stopping, custom class weighting).
* **MLOps & Deployment:** `FastAPI`, `Uvicorn`, `Joblib`, `cURL` (REST API serialization and inference).

---

## 📁 Repository Structure

```text
Customer_Intelligence_Engine/
│
├── data/
│   ├── raw/                 # Raw relational CSVs (ignored in git)
│   └── processed/           # Cleaned and merged tabular data
│
├── notebooks/
│   └── 01_data_exploration.ipynb  # EDA, baseline modeling, and NN training
│
├── src/
│   └── api/
│       ├── main.py                       # FastAPI application
│       ├── multimodal_churn_model.keras  # Saved Deep Learning Model
│       └── tfidf_vectorizer.pkl          # Saved NLP Vectorizer
│
├── requirements.txt         # Environment dependencies
└── README.md                # Project documentation
How to Run the API Locally
1. Clone the repository and install dependencies:
git clone [https://github.com/yourusername/Customer_Intelligence_Engine.git](https://github.com/yourusername/Customer_Intelligence_Engine.git)
cd Customer_Intelligence_Engine
pip install -r requirements.txt
2. Start the FastAPI Server:

Bash
cd src/api
uvicorn main:app --reload
3. Test the Inference Engine:
Send a POST request to the API simulating a customer experience. You can use the built-in Swagger UI at http://127.0.0.1:8000/docs or run the following cURL command:

Bash
curl -X 'POST' \
  '[http://127.0.0.1:8000/predict_churn](http://127.0.0.1:8000/predict_churn)' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "delivery_time_days": 14,
  "days_late": 5,
  "review_text": "Odorizável produto! Chegou quebrado e muito atrasado."
}'
Example API Response:

JSON
{
  "is_churn_risk": true,
  "churn_probability": 0.9632,
  "message": "Send $10 Apology Discount"
}
