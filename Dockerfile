# ==========================================
# Base Image
# ==========================================
FROM python:3.11-slim

# ==========================================
# Environment Variables
# ==========================================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ==========================================
# Working Directory
# ==========================================
WORKDIR /app

# ==========================================
# Install Linux Dependencies
# ==========================================
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# Install Python Packages
# ==========================================
COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install --no-cache-dir -r requirements.txt

# ==========================================
# Copy Project
# ==========================================
COPY . .

# ==========================================
# Create Runtime Directories
# ==========================================
RUN mkdir -p logs artifacts models mlruns

# ==========================================
# Expose Port
# ==========================================
EXPOSE 8000

# ==========================================
# Run FastAPI
# ==========================================
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]