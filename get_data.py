"""Загрузка тестовой коллекции Ag-valuate в папку data/.

Коллекция распространяется по лицензии CC BY-SA 4.0:
https://github.com/ielab/agvaluate

Запуск: python get_data.py
Результат:
  data/agvaluate/ - темы, запросы и оценки релевантности;
  data/grdc/      - 4003 отчёта GRDC в формате JSON.
Нужен установленный git.
"""
import os
import subprocess
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REPO = os.path.join(DATA, "agvaluate")
GRDC = os.path.join(DATA, "grdc")

os.makedirs(DATA, exist_ok=True)
if not os.path.isdir(REPO):
    print("Клонирование репозитория Ag-valuate...")
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ielab/agvaluate.git", REPO], check=True)
if not os.path.isdir(GRDC) or not os.listdir(GRDC):
    print("Распаковка отчётов GRDC...")
    os.makedirs(GRDC, exist_ok=True)
    arc = os.path.join(REPO, "data", "grdc_reports_json", "grdc_reports_json.tar.gz")
    with tarfile.open(arc) as tar:
        tar.extractall(GRDC)
print("Готово: документов в data/grdc -", len(os.listdir(GRDC)))
