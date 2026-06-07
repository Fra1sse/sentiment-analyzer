# # Реализован визуальный интерфейс сервиса на Streamlit
import streamlit as st
import requests
import time
import pandas as pd
import matplotlib.pyplot as plt

# # Слабая связанность: UI общается с бэкендом только по REST API. Никаких прямых импортов из папки бэкенда.
API_URL = "http://nginx/api"

st.set_page_config(page_title="Анализатор Тональности", layout="wide")
st.title("Панель Анализа Тональности Текстов")

# Функция проверки доступности API бэкенда
def check_api_status():
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False

# # Обработка сбоев: Если бэкенд упал, UI не падает с ошибкой, а показывает уведомление
if not check_api_status():
    st.error("Сервис временно недоступен. Пожалуйста, попробуйте обновить страницу позже.")
    st.stop()

# Инициализируем состояние сессии для отслеживания задач
if "task_id" not in st.session_state:
    st.session_state.task_id = None
if "polling" not in st.session_state:
    st.session_state.polling = False

# Разделяем интерфейс на две колонки
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Отправить текст на проверку")
    user_text = st.text_area("Введите текст (от 3 до 1000 символов):", height=150)
    
    if st.button("Анализировать"):
        if len(user_text.strip()) < 3:
            st.warning("Минимальная длина текста — 3 символа.")
        else:
            try:
                # Отправка текста на анализ (Эндпоинт 1)
                response = requests.post(
                    f"{API_URL}/analyze", 
                    json={"text": user_text}, 
                    timeout=5
                )
                if response.status_code == 202:
                    st.session_state.task_id = response.json()["task_id"]
                    st.session_state.polling = True
                    st.success("Задача успешно добавлена в очередь обработки!")
                else:
                    st.error(f"Ошибка сервера: {response.status_code}")
            except Exception as e:
                st.error(f"Не удалось связаться с сервером API: {e}")

    # # UX асинхронности: UI корректно обрабатывает ожидание (показывает спиннер), пока бэкенд выполняет задачу
    if st.session_state.polling and st.session_state.task_id:
        with st.spinner("Вычисление тональности моделью ONNX в фоне..."):
            completed = False
            for _ in range(30):  # Лимит ожидания в секундах
                time.sleep(1)
                try:
                    # Опрос статуса задачи (Эндпоинт 2)
                    status_resp = requests.get(f"{API_URL}/tasks/{st.session_state.task_id}", timeout=2)
                    if status_resp.status_code == 200:
                        data = status_resp.json()
                        if data["status"] == "SUCCESS":
                            res = data["result"]
                            st.metric("Результат анализа:", res["sentiment"].upper())
                            st.metric("Уверенность (Confidence):", f"{res['confidence']*100:.1f}%")
                            st.caption(f"Время выполнения на воркере: {res['latency_ms']:.2f} ms")
                            completed = True
                            st.session_state.polling = False
                            st.session_state.task_id = None
                            break
                        elif data["status"] == "FAILURE":
                            st.error(f"Ошибка во время анализа: {data['result']['error']}")
                            st.session_state.polling = False
                            st.session_state.task_id = None
                            break
                except Exception as e:
                    st.error(f"Ошибка подключения: {e}")
                    break
            if not completed:
                st.warning("Время ожидания задачи истекло.")
                st.session_state.polling = False

with col2:
    st.subheader("Аналитика и Статистика")
    try:
        # Загрузка истории из базы данных (Эндпоинт 3)
        history_resp = requests.get(f"{API_URL}/history", timeout=5)
        if history_resp.status_code == 200:
            records = history_resp.json()
            if records:
                df = pd.DataFrame(records)
                
                # # Визуальная репрезентация: Результат работы модели отображается на графике на веб-странице
                sentiment_counts = df["sentiment"].value_counts()
                
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = ["#4CAF50", "#F44336", "#FFC107"]
                sentiment_counts.plot(kind="bar", color=colors[:len(sentiment_counts)], ax=ax)
                ax.set_title("Общее распределение тональностей текстов")
                ax.set_xlabel("Тональность")
                ax.set_ylabel("Количество проверок")
                plt.tight_layout()
                
                # Рисуем график на странице
                st.pyplot(fig)
                
                # Вывод таблицы с последними записями
                st.write("История последних проверок:")
                st.dataframe(df[["text", "sentiment", "confidence", "created_at"]].head(10))
            else:
                st.info("История проверок пока пуста. Отправьте текст на анализ, чтобы построить график.")
    except Exception as e:
        st.warning(f"Не удалось загрузить данные истории: {e}")