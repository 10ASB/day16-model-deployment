FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir fastapi uvicorn scikit-learn joblib httpx streamlit
COPY practical.py .
RUN python practical.py
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "practical:app", "--host", "0.0.0.0", "--port", "8000"]
