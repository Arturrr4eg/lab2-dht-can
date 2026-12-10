# ЛР2. Распределённый поиск: CAN vs ping-pong

Каракашян Артур, группа БПМ-23-ПО-1, вариант 37: алгоритм CAN, 1100 узлов,
массовый отказ 4 % узлов, 19 200 запросов на конфигурацию.

Отчёт: [ЛР2_CAN_Каракашян.docx](ЛР2_CAN_Каракашян.docx)

## Состав

| Файл | Назначение |
|---|---|
| `sim.py` | дискретно-событийный симулятор: CAN, ping-pong (Gnutella-подобный), churn, массовый отказ; все параметры — класс `Config` |
| `run_all.py` | запуск всех 17 прогонов параллельно → `results/` |
| `analyze.py` | статистика (`results/summary.json`, `results/summary.csv`) и графики (`figures/`) |
| `make_report.py` | сборка отчёта .docx |
| `results/` | сырые данные по каждому запросу и тику (`*.npz`) и параметры прогонов (`*.json`) |

Сценарии: `stable` — эксп. 1, `churn` — эксп. 2, `churn_mass` — эксп. 3.

## Воспроизведение

```
python -m venv .venv
.venv/Scripts/pip install numpy matplotlib python-docx
.venv/Scripts/python run_all.py
.venv/Scripts/python analyze.py
.venv/Scripts/python make_report.py
```

Один прогон: `python sim.py --algo can --scenario churn_mass --dims 4`.
