FROM python:3.9-slim

WORKDIR /app

# Enable unbuffered logging
ENV PYTHONUNBUFFERED=1
ENV PORT=7860

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all application files
COPY . .

# Run uvicorn bounded to port 7860 as required by HF Spaces
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
