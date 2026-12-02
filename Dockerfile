FROM python:3.11-slim
WORKDIR /app

# Install build dependencies (if needed) and cleanup
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . ./

ENV PORT=8000
EXPOSE 8000
CMD ["gunicorn","app:app","--bind","0.0.0.0:8000","--workers","1","--worker-class","gthread","--threads","2","--timeout","240","--graceful-timeout","30","--access-logfile","-","--error-logfile","-"]