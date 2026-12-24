"""NeuroScan API: upload a scan, get a prediction, a heatmap and an honest "not sure".

  uvicorn api:app --port 5001
"""
import base64
import io
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from src import settings
from src.inference import Predictor, ScanError, read_scan

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("neuroscan")

RESULTS = Counter("neuroscan_results_total", "Uploads by outcome", ["organ", "result"])
SECONDS = Histogram("neuroscan_predict_seconds", "Time to answer an upload")
DISTANCE = Histogram("neuroscan_guard_distance_ratio",
                     "Distance from the training scans divided by the limit; a rise means drift",
                     buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor()
    report = settings.REPORT_PATH
    app.state.report = json.loads(report.read_text()) if report.exists() else {}
    yield


app = FastAPI(title="NeuroScan API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.ALLOWED_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.id = uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.id
    return response


def to_base64_jpeg(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


@app.get("/health")
def health():
    """The process is up."""
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request):
    """The model is loaded and can answer."""
    if getattr(request.app.state, "predictor", None) is None:
        raise HTTPException(503, "The model is still loading.")
    return {"status": "ready", "device": request.app.state.predictor.device}


@app.get("/model-info")
def model_info(request: Request):
    """Measured results from reports/evaluation.json, so the web app never types in its own."""
    return {"model": "EfficientNet-B0", "input": "224 x 224 grayscale",
            "review_below": settings.REVIEW_BELOW, "evaluation": request.app.state.report}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# A plain function, not async: FastAPI runs it in a worker thread, so a slow scan
# does not block other requests.
@app.post("/predict")
def predict(request: Request, image: UploadFile = File(...)):
    start = time.perf_counter()
    try:
        if (image.size or 0) > settings.MAX_UPLOAD_BYTES:
            raise ScanError("The file is larger than 50 MB.", 413)
        predictor = request.app.state.predictor
        result = predictor.analyse(read_scan(image.file.read(), image.filename or ""))
    except ScanError as error:
        RESULTS.labels("unknown", "rejected").inc()
        # File names can hold patient names, so they are never logged.
        log.info("request=%s rejected status=%d reason=%s", request.state.id, error.status, error)
        raise HTTPException(error.status, str(error)) from error

    seconds = time.perf_counter() - start
    outcome = "needs_review" if result.needs_review else result.prediction.lower()
    RESULTS.labels(result.organ, outcome).inc()
    SECONDS.observe(seconds)
    DISTANCE.observe(result.distance / predictor.guard.limit)
    log.info("request=%s organ=%s outcome=%s seconds=%.3f", request.state.id, result.organ,
             outcome, seconds)
    return {
        "request_id": request.state.id,
        "prediction": result.prediction,
        "confidence": result.confidence,
        "normal_prob": result.normal_prob,
        "tumor_prob": result.tumor_prob,
        "organ": result.organ,
        "needs_review": result.needs_review,
        "networks_disagree": result.networks_disagree,
        "gradcam_image": to_base64_jpeg(result.heatmap),
        "outline_image": to_base64_jpeg(result.outline) if result.outline else None,
        "outline_share": round(result.outline_share, 4),
        "original_image": "data:image/jpeg;base64," + to_base64_jpeg(result.scan),
        "inference_time": f"{seconds:.3f}",
    }


class WebApp(StaticFiles):
    """Serve the built React app; unknown paths get index.html so /upload survives a refresh."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as error:
            if error.status_code != 404 or "." in path.rsplit("/", 1)[-1]:
                raise
            return await super().get_response("index.html", scope)


if settings.WEB_DIR.exists():
    app.mount("/", WebApp(directory=settings.WEB_DIR, html=True), name="web")
