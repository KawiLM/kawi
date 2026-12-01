FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md /src/
COPY src /src/src
RUN pip install --no-cache-dir "/src[serve]"
COPY serve/gateway/app.py serve/gateway/index.html ./
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
