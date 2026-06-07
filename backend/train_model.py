# # Своя модель: Процесс обучения собственной легковесной модели классификации тональности
import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import skl2onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

def train_and_export():
    # Обучающая выборка
    texts = [
        "Мне очень нравится этот сервис, всё работает отлично!",
        "Замечательный и удобный интерфейс.",
        "Прекрасное обслуживание и быстрая доставка.",
        "Ужасный опыт, приложение постоянно падает.",
        "Продукт не стоит своих денег, не рекомендую.",
        "Очень плохое качество сборки и обслуживания.",
        "Обычный товар, ничего выдающегося.",
        "Довольно неплохо, но есть над чем работать."
    ]
    labels = ["positive", "positive", "positive", "negative", "negative", "negative", "neutral", "neutral"]

    # Обучение базового TF-IDF векторизатора
    vectorizer = TfidfVectorizer(max_features=1000)
    X_train = vectorizer.fit_transform(texts).toarray().astype(np.float32)

    # Обучение модели
    model = LogisticRegression()
    model.fit(X_train, labels)

    # Создаем папку для весов модели
    os.makedirs("/app/model_weights", exist_ok=True)

    # Сохраняем словарь признаков для токенизации при инференсе,
    # явно приводя numpy.int64 к стандартному типу int для корректной записи в JSON
    vocab = {key: int(val) for key, val in vectorizer.vocabulary_.items()}
    with open("/app/model_weights/vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=4)

    # # Оптимизация инференса: Конвертация обученной модели sklearn в формат ONNX
    initial_type = [('float_input', FloatTensorType([None, X_train.shape[1]]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=12)
    
    with open("/app/model_weights/sentiment_model.onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())
    print("Модель успешно обучена и экспортирована в ONNX.")

if __name__ == "__main__":
    train_and_export()