FROM python:3.12.12-slim-bookworm
WORKDIR /app
RUN pip install --no-cache-dir "ray[serve]==2.49.2" "protobuf==6.33.6"
COPY app.py serve.yaml /app/
