FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# The CPU build of torch keeps the image small. Override for a GPU server.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch==2.16.0 torchvision==0.29.2 --index-url $TORCH_INDEX
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY api.py best_model.pth outline_model.pth guard.npz ./
COPY models ./models
COPY src ./src
COPY reports/evaluation.json ./reports/
COPY --from=web /web/dist ./frontend/dist
RUN useradd --create-home app
USER app
EXPOSE 5001
HEALTHCHECK --start-period=30s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:5001/ready')"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "5001"]
