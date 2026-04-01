# Student Performance Prediction System

A simple mini project that predicts **PASS / FAIL** from:
- Attendance
- Assignment
- Quiz
- Exam

## Rules
- **Attendance < 70** => automatic **FAIL**
- **Weighted score < 50** => **FAIL**
- Otherwise, the ML model predicts the final result

Weighted score formula:
- Assignment = 20%
- Quiz = 20%
- Exam = 60%

## Project structure
- `docs/` -> final hosted frontend for GitHub Pages
- `backend/` -> FastAPI backend source
- `data/` -> dataset
- `model/` -> trained model file

## Frontend hosting
This project is prepared so you can push it to GitHub and use **GitHub Pages** from the `docs/` folder.

The frontend already calls this hosted API:
- `https://student-performance-prediction-system-y5pm.onrender.com/predict`

So for frontend demo, you do not need to run anything locally after pushing.

## Backend source
Backend files are kept in the repo as source code and for future retraining/redeployment.

## Local backend run (optional)
```bash
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python relabel_and_retrain.py
uvicorn api:app --reload --port 8000
```
