FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY public public
COPY api api
COPY engine.py .
USER 10001
EXPOSE 8000
CMD ["uvicorn","api.index:app","--host","0.0.0.0","--port","8000"]
