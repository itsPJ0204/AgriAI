@echo off
echo Starting AgriAI Liquid Glass...

:: Start FastAPI Backend in a new window
echo Starting FastAPI Backend on port 8000...
start "AgriAI Backend" cmd /k "set TF_ENABLE_ONEDNN_OPTS=0 && uvicorn api:app --reload --host 0.0.0.0 --port 8000"

:: Start Vite Frontend in this window
echo Starting Vite Frontend...
cd frontend
npm run dev
