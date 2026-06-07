# # Валидация данных: Написаны строгие Pydantic-схемы с указанием типов и ограничений
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime

class AnalysisRequest(BaseModel):
    text: str = Field(
        ..., 
        min_length=3, 
        max_length=1000, 
        description="Текст для анализа тональности (от 3 до 1000 символов).",
        json_schema_extra={"example": "Это отличный сервис, мне очень нравится!"}
    )

class AnalysisResponse(BaseModel):
    task_id: str = Field(..., description="ID асинхронной задачи в очереди Celery.")

class TaskStatusResponse(BaseModel):
    task_id: str
    status: str = Field(..., description="Статус выполнения (PENDING, SUCCESS, FAILURE).")
    result: dict | None = Field(None, description="Результат анализа при успешном выполнении.")

class RecordResponse(BaseModel):
    id: int
    text: str
    sentiment: str
    confidence: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)