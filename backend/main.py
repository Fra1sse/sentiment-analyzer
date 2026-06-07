# # Реализованный API бэкенд на FastAPI
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text
from prometheus_fastapi_instrumentator import Instrumentator
import redis

from backend.config import settings
from backend.database import get_db
from backend.schemas import AnalysisRequest, AnalysisResponse, TaskStatusResponse, RecordResponse
from backend.tasks import celery_app, analyze_text_task
from backend.models import SentimentRecord
from backend.ml_model import SentimentClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# # Управление жизненным циклом контекстных переменных через lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Инициализация соединений при старте приложения.")
    app.state.redis_client = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, decode_responses=True)
    app.state.model = SentimentClassifier(settings.MODEL_PATH, settings.VOCAB_PATH)
    yield
    logger.info("Закрытие соединений при остановке приложения.")
    app.state.redis_client.close()

app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs"
)

# Разрешаем CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# # Метрики: Сбор метрик RPS и времени ответов с помощью Prometheus
Instrumentator().instrument(app).expose(app, endpoint="/metrics")

# # Обработка ошибок: Кастомные обработчики ошибок для возврата понятного JSON
@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "Client/Server Error", "detail": exc.detail}
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    logger.error(f"Непредвиденная системная ошибка: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error", "detail": "Внутренняя ошибка сервера."}
    )

@app.post("/analyze", response_model=AnalysisResponse, status_code=status.HTTP_202_ACCEPTED)
async def analyze_sentiment(payload: AnalysisRequest):
    try:
        # # Stateless архитектура: API не хранит состояние, все уходит в очередь Redis
        task = analyze_text_task.delay(payload.text)
        return AnalysisResponse(task_id=task.id)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Не удалось запланировать задачу в очереди: {str(e)}"
        )

@app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    task_result = celery_app.AsyncResult(task_id)
    response = {"task_id": task_id, "status": task_result.status, "result": None}
    
    if task_result.status == "SUCCESS":
        response["result"] = task_result.result
    elif task_result.status == "FAILURE":
        response["result"] = {"error": str(task_result.info)}
        
    return response

@app.get("/history", response_model=list[RecordResponse])
async def get_history(db: Session = Depends(get_db)):
    records = db.query(SentimentRecord).order_by(SentimentRecord.created_at.desc()).limit(100).all()
    return records

# # API Health Check: Эндпоинт проверки здоровья (БД, Redis и ML-модель)
@app.get("/health")
async def health_check(db: Session = Depends(get_db)):
    health_status = {"status": "healthy", "components": {}}
    
    # Проверка БД
    try:
        db.execute(text("SELECT 1"))
        health_status["components"]["database"] = "ok"
    except Exception as e:
        health_status["status"] = "unhealthy"
        health_status["components"]["database"] = f"error: {str(e)}"
        
    # Проверка Redis
    try:
        app.state.redis_client.ping()
        health_status["components"]["redis"] = "ok"
    except Exception as e:
        health_status["status"] = "unhealthy"
        health_status["components"]["redis"] = f"error: {str(e)}"
        
    # Проверка модели
    if app.state.model.session is not None:
        health_status["components"]["ml_model"] = "ok"
    else:
        health_status["status"] = "unhealthy"
        health_status["components"]["ml_model"] = "not_loaded"

    if health_status["status"] == "unhealthy":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=health_status)
        
    return health_status