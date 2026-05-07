FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy dashboard code
COPY streamlit_app.py .

# Create .streamlit config directory
RUN mkdir -p ~/.streamlit

# Create streamlit config to disable browser opening and telemetry
RUN echo "\
[client]\n\
showErrorDetails = false\n\
[logger]\n\
level = info\n\
[server]\n\
port = 8501\n\
headless = true\n\
enableXsrfProtection = false\n\
" > ~/.streamlit/config.toml

# Expose port
EXPOSE 8501

# Run Streamlit app
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
