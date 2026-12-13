FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MODEL_DIR=/models/casie-event-detector
# CPU-only torch keeps the image small
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install "transformers>=4.44" fastapi "uvicorn[standard]" numpy datasets
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps -e .
# model weights are mounted (compose) or copied into /models, not baked into git
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "eventdet.serve:app", "--host", "0.0.0.0", "--port", "8000"]
