# 🛡️ SMS Spam Moderation & Analytics Dashboard

A full-stack machine learning web application built with **Flask**, **Scikit-learn**, and **Tailwind CSS**. This tool automatically classifies incoming SMS messages as either Spam or Ham (normal) using a tuned Logistic Regression model, provides real-time analytics with **Chart.js**, and supports batch processing via CSV file uploads.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-green)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Tailwind CSS](https://img.shields.io/badge/Tailwind-CSS-blueviolet)

---

## 🚀 Key Features

*   **Real-Time Prediction:** Instantly evaluate single SMS inputs with probability confidence scores.
*   **Batch CSV Processing:** Upload bulk message datasets to automatically parse, classify, and log hundreds of entries at once.
*   **Interactive Analytics Dashboard:** Visualizes overall message metrics, spam-to-ham ratios, and historical trends using **Chart.js**.
*   **Data Persistence:** Uses Flask-SQLAlchemy and SQLite to securely store message history and prediction logs.
*   **Optimized ML Pipeline:** Leverages an engineered Scikit-learn model configured to handle dataset class imbalance and multi-word feature extraction.

---

## 🧠 Machine Learning & Data Analysis Highlights

*   **Handling Class Imbalance:** Built using `LogisticRegression(class_weight='balanced')` to heavily penalize false negatives, significantly improving spam recall compared to default baseline models.
*   **Feature Extraction (`TfidfVectorizer`):** Utilizes unigrams and bigrams (`ngram_range=(1, 2)`) along with English stop-word removal to capture key promotional phrases (e.g., "free cash", "call now").
*   **Custom Decision Thresholding:** Adjusted the default classification threshold from $0.5$ down to $0.3$ using `predict_proba()` to aggressively catch borderline spam messages.
*   **Serialization:** Models and vectorizers are efficiently saved and loaded using **Joblib**.

---

## 🛠️ Tech Stack

*   **Backend:** Python, Flask, Flask-SQLAlchemy
*   **Machine Learning:** Scikit-learn, Pandas, Joblib
*   **Frontend:** HTML5, Tailwind CSS, Chart.js
*   **Database:** SQLite

---

## 📁 Project Structure

```text
sms_dashboard/
│
├── app.py                  # Main Flask application & routes
├── model.pkl               # Trained Logistic Regression model (Joblib)
├── vectorizer.pkl          # Fitted TfidfVectorizer (Joblib)
├── requirements.txt        # Project dependencies
├── instance/
│   └── messages.db         # SQLite database
└── templates/
    └── dashboard.html      # Frontend UI template with Tailwind & Chart.js