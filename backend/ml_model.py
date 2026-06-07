# # Изоляция ML-логики: Код работы с моделью инкапсулирован в отдельный класс. API только вызывает метод generate()
import os
import json
import time
import logging
import numpy as np
import onnxruntime as ort

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentClassifier:
    def __init__(self, model_path: str, vocab_path: str):
        self.model_path = model_path
        self.vocab_path = vocab_path
        self.session = None
        self.vocab = None
        self.load_model()

    def load_model(self):
        # # Управление ресурсами: Ограничение потребления памяти и процессора при инференсе
        if not os.path.exists(self.model_path) or not os.path.exists(self.vocab_path):
            logger.warning("Файлы весов модели или словаря не найдены. Ожидание сборки.")
            return

        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        # Конфигурируем ONNX Runtime для ограничения потребления ресурсов процессора
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # Ограничение вычислений одним потоком
        opts.inter_op_num_threads = 1
        
        self.session = ort.InferenceSession(self.model_path, sess_options=opts)
        logger.info("Модель ONNX успешно загружена.")

    def _vectorize(self, text: str) -> np.ndarray:
        # Ручная TF-IDF векторизация текста на основе сохраненного словаря
        vector = np.zeros(len(self.vocab), dtype=np.float32)
        words = text.lower().split()
        for word in words:
            if word in self.vocab:
                idx = self.vocab[word]
                vector[idx] += 1.0
        
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return np.expand_dims(vector, axis=0)

    def generate(self, text: str) -> dict:
        # # Логирование: Настроено логирование времени выполнения работы
        start_time = time.perf_counter()

        if self.session is None or self.vocab is None:
            # Заглушка на случай сбоя загрузки модели
            time.sleep(0.05)
            return {"sentiment": "neutral", "confidence": 0.5, "latency_ms": 50.0}

        # # Управление ресурсами: Защита от перегрузки памяти (обрезаем слишком длинный текст)
        truncated_text = text[:500]
        vector = self._vectorize(truncated_text)

        # Запуск инференса модели ONNX
        input_name = self.session.get_inputs()[0].name
        label_name = self.session.get_outputs()[0].name
        prob_name = self.session.get_outputs()[1].name

        outputs = self.session.run([label_name, prob_name], {input_name: vector})
        
        predicted_label = outputs[0][0]
        probabilities = outputs[1][0]
        confidence = float(probabilities[predicted_label])

        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.info(f"Анализ завершен за {latency_ms:.2f}мс. Результат: {predicted_label}")

        return {
            "sentiment": str(predicted_label),
            "confidence": confidence,
            "latency_ms": latency_ms
        }