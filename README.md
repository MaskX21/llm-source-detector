# LLM Source Detector

A Machine Learning-based web application that predicts which Large Language Model (LLM) most likely generated a given piece of text.

The project uses Python, Scikit-learn, and FastAPI to classify text and provide predictions through a simple web interface.

## Overview

With the increasing use of AI tools, identifying the possible source of AI-generated text has become an interesting machine learning challenge.

This project explores text classification techniques to predict the likely LLM behind a given text sample.

## Features

- **Text Classification:** Predicts the probable source LLM.
- **Machine Learning:** Uses a trained classification model.
- **FastAPI Backend:** Provides API endpoints for predictions.
- **Web Interface:** Allows users to submit text and view results.
- **REST API:** Supports programmatic access to predictions.
- **Interactive API Documentation:** Available through FastAPI Swagger UI.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Scikit-learn | Machine Learning |
| FastAPI | Backend API |
| HTML | Webpage structure |
| CSS | Interface styling |
| JavaScript | Frontend functionality |
| Joblib | Model loading |
| Pandas | Data handling |

## Project Structure

```text
llm-source-detector/
│
├── backend/
│   ├── main.py
│   ├── train_model.py
│   └── model.joblib
│
├── data/
│   └── train.csv
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/MaskX21/llm-source-detector.git
```

### 2. Navigate to the project

```bash
cd llm-source-detector
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the FastAPI server:

```bash
uvicorn backend.main:app --reload
```

Open the application API documentation:

```text
http://127.0.0.1:8000/docs
```

## How It Works

1. The user enters a text sample.
2. The frontend sends the text to the backend.
3. FastAPI processes the request.
4. The trained machine learning model analyzes the input.
5. The application returns the predicted LLM source.

## Future Improvements

- Improve classification performance.
- Experiment with advanced NLP techniques.
- Support additional LLM models.
- Improve prediction confidence and explainability.
- Deploy the application online.

## Author

**Tanuj**

GitHub: [@MaskX21](https://github.com/MaskX21)

---

If you find this project interesting, consider giving the repository a star!
