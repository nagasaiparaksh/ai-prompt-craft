FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY promptcraft ./promptcraft
ENV PROMPTCRAFT_DB=/data/promptcraft.db
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "promptcraft.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
