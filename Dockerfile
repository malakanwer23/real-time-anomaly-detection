# One image for both services. docker-compose.yml picks the command.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/srv
WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Train inside the image, so the model always matches the installed scikit-learn.
RUN python -m scripts.bootstrap \
    && useradd --create-home monitor \
    && mkdir -p var \
    && chown monitor var

USER monitor
EXPOSE 8000 8501
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
