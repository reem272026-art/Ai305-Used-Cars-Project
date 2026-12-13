FROM python:3.12-slim

WORKDIR /app

# Install the exact library versions the models were trained with
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code and the saved models
COPY app.py preprocessing.py ./
COPY models/ ./models/

# Print logs straight to the terminal (docker logs)
ENV PYTHONUNBUFFERED=1
EXPOSE 5000

CMD ["python", "app.py"]
