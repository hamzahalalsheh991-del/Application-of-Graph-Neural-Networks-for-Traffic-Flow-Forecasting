# Прогнозирование транспортных потоков с помощью графовых нейронных сетей

Прогноз скорости движения на 15, 30 и 60 минут по данным дорожных датчиков. Проверяется гипотеза: **использование графа дорожной сети повышает точность прогноза**.

Проект выполняется в рамках выпускной квалификационной работы, Московский авиационный институт (МАИ).

- Автор: Халалше Хамза Табет Саид
- Научный руководитель: Стрижак Сергей Владимирович

![Графы METR-LA и PEMS-BAY](docs/graph.png)

## Состояние работы

- [x] Изучение литературы
- [x] Подготовка METR-LA и PEMS-BAY
- [x] Построение графа дорожной сети
- [x] Код моделей, обучения и оценки
- [ ] Простые прогнозы и обучение GRU
- [ ] Обучение Graph WaveNet
- [ ] Сравнение моделей и анализ ошибок

Результаты появятся здесь после обучения.

## Данные

| | METR-LA | PEMS-BAY |
|---|---|---|
| Территория | Лос-Анджелес | залив Сан-Франциско |
| Период | март – июнь 2012 | январь – май 2017 |
| Датчики (узлы) | 207 | 325 |
| Рёбра графа без петель | 1515 | 2369 |
| Шаги по 5 минут | 34 272 | 52 116 |
| Измерение | скорость, миль/ч | скорость, миль/ч |

Источники: [Zenodo](https://zenodo.org/records/5146275) (скорости), [DCRNN](https://github.com/liyaguang/DCRNN) (расстояния и координаты датчиков).

## Модели

| Модель | Граф | Назначение |
|---|---|---|
| `naive` | нет | повторяет последнее измерение |
| `historical_average` | нет | среднее для того же дня недели и времени |
| `gru` | нет | временная модель |
| `gwnet` | дорожный + обучаемый | Graph WaveNet |
| `gwnet_fixed` | дорожный | Graph WaveNet без обучаемых связей |
| `gwnet_nograph` | нет | та же архитектура без обмена между датчиками |

Главная проверка гипотезы: `gwnet_fixed` и `gwnet` против `gwnet_nograph`.

Модели написаны на чистом PyTorch, PyTorch Geometric и DGL не требуются.

## Структура

```
configs/       параметры моделей
trafficgnn/    data.py     чтение, очистка, временные окна
               graph.py    построение графа
               models.py   GRU и Graph WaveNet
               metrics.py  MAE, RMSE, MAPE с учётом пропусков
               engine.py   оценка и загрузка весов
scripts/       скачивание, анализ, обучение, оценка, рисунки
tests/         тесты на синтетических данных
results/       метрики и рисунки
```

## Запуск

Нужен Python 3.10 или новее. Для обучения рекомендуется GPU.

```bash
pip install -r requirements.txt
python -m pytest -q
bash scripts/download_data.sh

# 1. Анализ данных и рисунок графа
python scripts/analyze_dataset.py --name metr-la
python scripts/visualize.py --name metr-la

# 2. Прогнозы без обучения
python scripts/baselines.py --name metr-la

# 3. Обучение
python scripts/train.py --config configs/gru.yaml
python scripts/train.py --config configs/gwnet.yaml
python scripts/train.py --config configs/gwnet_fixed.yaml
python scripts/train.py --config configs/gwnet_nograph.yaml

# 4. Оценка, таблица и рисунки
for m in gru gwnet gwnet_fixed gwnet_nograph; do
  python scripts/evaluate.py --checkpoint runs/metr-la_${m}_seed0/best.pt
done
python scripts/compare.py
python scripts/visualize.py --checkpoint runs/metr-la_gwnet_seed0/best.pt --sensor 0
```

Для второго набора добавьте к обучению `--name pems-bay`. Для надёжного сравнения повторите обучение с `--seed 1` и `--seed 2`.

Вместо CSV можно положить в `data/` файлы `metr-la.h5` и `pems-bay.h5` из репозитория DCRNN: они имеют приоритет.

## Методика

- Разделение 70/10/20 по времени, без перемешивания.
- Нули в данных считаются пропусками. Они исключены из функции потерь и метрик.
- На входе пропуск заполняется последним измерением не старше часа, иначе средним (`fill: ffill`).
- Среднее и отклонение считаются только по обучающему периоду.
- Вес ребра: `W = exp(-(d / σ)²)`, веса меньше 0,1 обнуляются.
- История 12 шагов, прогноз 12 шагов. Ошибки считаются в милях в час.

## Ограничения

- Один датчик в METR-LA и шесть в PEMS-BAY не имеют рёбер: дорожный граф им не помогает.
- Сравнивать результаты с опубликованными нужно осторожно: в статьях может отличаться обработка пропусков.

## Источники

1. Li Y. et al. Diffusion convolutional recurrent neural network: data-driven traffic forecasting. ICLR, 2018.
2. Wu Z. et al. Graph WaveNet for deep spatial-temporal graph modeling. IJCAI, 2019.
3. Cho K. et al. Learning phrase representations using RNN encoder-decoder. EMNLP, 2014.
