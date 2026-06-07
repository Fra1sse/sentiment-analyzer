# # Асинхронная очередь задач: Интегрирован Celery. Тяжелые задачи вынесены в воркеры
import os
from celery import Celery
from celery.signals import worker_shutdown
from backend.config import settings
from backend.ml_model import SentimentClassifier
from backend.database import SessionLocal
from backend.models import SentimentRecord

# Инициализация Celery
celery_app = Celery(
    "tasks",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

# Глобальный объект классификатора
classifier = None

def get_classifier():
    global classifier
    if classifier is None:
        classifier = SentimentClassifier(settings.MODEL_PATH, settings.VOCAB_PATH)
    return classifier

# # Graceful Shutdown: Корректное завершение работы при остановке контейнера (SIGTERM)
@worker_shutdown.connect
def handle_worker_shutdown(sender, **kwargs):
    print("Celery воркер останавливается. Завершение активных процессов...")

@celery_app.task(name="tasks.analyze_text_task")
def analyze_text_task(text: str) -> dict:
    clf = get_classifier()
    
    # Запуск ML-инференса
    inference_result = clf.generate(text)
    
    # Сохранение результатов в PostgreSQL
    db = SessionLocal()
    try:
        record = SentimentRecord(
            text=text,
            sentiment=inference_result["sentiment"],
            confidence=inference_result["confidence"]
        )
        db.add(record)
        db.commit()
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()
        
    return inference_result