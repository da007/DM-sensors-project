"""Общие настройки проекта: пути, датчики, классы, параметры обработки."""

from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "fire_hall.csv"  # исходная таблица Mendeley Data
WORK = ROOT / "work"  # подготовленные таблицы и обученная модель
RESULTS = ROOT / "results"  # итоговые таблицы (CSV) и графики (PNG)

SEED = 42
TICK = "10s"  # датчики передают показания раз в 10 секунд
BASE_WINDOW = "30min"  # окно, по которому оценивается обычный уровень датчика
BASE_LAG = 6  # отступ окна от текущего момента, тактов (1 минута)
TREND_LAG = 12  # интервал для расчёта скорости изменения, тактов (2 минуты)
FROZEN_RUN = 6  # столько одинаковых записей датчика подряд считаются остановкой записи
MIN_SENSORS = 5  # такт отбрасывается, если ответило меньше датчиков
TEST_DAY = "2023-07-13"  # последний день измерений отложен для итоговой проверки

# Короткое имя канала → столбец исходной таблицы.
CHANNELS = {
    "CO2": "CO2_Room",
    "CO": "CO_Room",
    "H2": "H2_Room",
    "VOC": "VOC_Room_RAW",
    "PM05": "PM05_Room",
    "PM10": "PM10_Room",
    "PM25": "PM25_Room",
    "SIZE": "PM_Room_Typical_Size",
    "TEMP": "Temperature_Room",
    "HUM": "Humidity_Room",
}
CHANNEL_RU = {
    "CO2": "CO₂",
    "CO": "CO",
    "H2": "H₂",
    "VOC": "ЛОС",
    "PM05": "частицы 0,5 мкм",
    "PM10": "частицы 1 мкм",
    "PM25": "частицы 2,5 мкм",
    "SIZE": "размер частиц",
    "TEMP": "температура",
    "HUM": "влажность",
}
# Каналы с длинным правым хвостом переводятся в логарифмическую шкалу.
LOG_CHANNELS = ["CO", "H2", "VOC", "PM05", "PM10", "PM25"]

FEATURES = "all"  # набор признаков, выбранный перекрёстной проверкой (см. classify.py)

CLASSES = ["Фон", "Помеха", "Пожар"]
CLASS_COLOR = {"Фон": "#00b894", "Помеха": "#257de0", "Пожар": "#f47230"}
FIRE = 2

SCENARIO_RU = {
    "Wood": "Древесина",
    "Candles": "Свечи",
    "Lunts": "Фитили",
    "Cable": "Кабель",
    "Smoke": "Дым-машина",
    "CO": "Газ CO",
    "Deodorant": "Дезодорант",
    "Ethanol": "Этанол",
    "Exhaust": "Выхлопные газы",
    "Green_Waste": "Растительные отходы",
    "Welding": "Сварка",
    "Abrasive_Cutting": "Резка металла",
    "Background": "Фон",
}
FIRE_SCENARIOS = ["Wood", "Candles", "Lunts", "Cable"]
