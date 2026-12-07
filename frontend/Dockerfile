
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

# Install only the dependencies needed by the Streamlit frontend
RUN pip install --no-cache-dir \
    streamlit==1.67.0 \
    plotly==7.1.0 \
    requests==2.34.2 \
    pandas==3.1.1

# Copy application source code
COPY . .

# Streamlit listens on port 8501
EXPOSE 8501

# Start the Streamlit dashboard
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501"]