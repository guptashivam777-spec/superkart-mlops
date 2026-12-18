# Lightweight Python base image
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so this layer is cached between code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the Streamlit app
COPY . .

# HF Spaces run the container as a non-root user: give the HF cache a writable home
ENV HF_HOME=/tmp/hf_cache

# Hugging Face Spaces route traffic to port 7860
EXPOSE 7860

# XSRF/CORS off so file upload works inside the HF Spaces iframe
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
