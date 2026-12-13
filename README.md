# GSAIS · видообразование и планирование пути робота

Как меняется поиск, если образовать группы похожих решений и распределить между ними потомство? Мы перенесли опубликованный GSAIS на Python, проверили его на одинаковых с исходным кодом стартовых популяциях и исследовали, как мобильный робот находит обход после перекрытия прохода.

[Презентация](presentation/index.html) · [Интерактивная демонстрация](presentation/demo/index.html) · [Методика и команды](experiments/reference.md) · [Сводка функций](results/reference/summary.csv) · [Сводка маршрутов](results/planning/summary.csv)

Для показа или сдачи скачайте [GSAIS.html](presentation/GSAIS.html) через Download raw file и откройте в браузере. В докладе 25 слайдов и 29 дополнительных для обсуждения. Стрелки листают слайды, **F** включает полный экран, **Q** открывает указатель вопросов. Кнопка «К докладу» возвращает на прежний слайд. На слайде 23 можно посмотреть два исхода перекрытия, на слайде 24 — запись с запасным маршрутом.

На слайдах 11 и 13 кнопки внутри слайда переключают этапы, а стрелки переводят на соседний слайд. На слайде 11 ползунок меняет стоимость группы A. Кнопка «Вернуть 3,65» восстанавливает исходное распределение 54 и 46 мест.

Для редактирования используйте `presentation/index.html` и файлы рядом с ним. После правок пересоберите автономную версию командой `python3 presentation/package.py presentation/GSAIS.html` из корня проекта. Сборка использует стандартную библиотеку Python. Графики, интерактивные примеры и демонстрации работают без сети. Интернет понадобится только для перехода к внешним источникам и исходным данным.

## Результаты

- **Контрольные функции.** На шести функциях в размерностях 30 и 100 при 10 000 оценок Python-перенос Reference выиграл у нашего GA 359 из 360 пар. В каждой из 12 постановок преимущество сохраняется после поправки Холма. Условия исходной статьи включали лимит 10 секунд и другой набор конкурентов. [Парные сравнения](results/reference/comparisons.csv)
- **Компоненты.** В сравнении с теми же операторами и одной группой выигрыш подтверждён на сфере и Розенброке при 100 переменных. На Растригине результат 22/30 и скорректированное p ≈ 0,129. Отдельная квота мутаций в Modified потребовала дополнительных оценок, при фиксированном бюджете Reference выиграл 294 из 360 пар. [Абляции](presentation/assets/ref-ablation.svg)
- **Робот.** В проходе шириной 0,50 м после учёта габарита и запаса медиана длины у Reference составила 11,282 м, у GA — 11,405 м. На 30 отложенных картах Reference выиграл по стоимости на 23 картах. Типичная парная разница составила около 8 мм. Время на один запуск у GA было меньше. [Результаты по картам](results/planning/comparisons.csv)
- **Перекрытие.** При переносе 100 лучших старых кандидатов Reference получил допустимый путь в 17 из 30 запусков, GA — в 5. Свежий старт дал обоим 30/30. В отдельной серии на 30 новых стартах сохранение представителя каждого найденного обхода дало 30/30 уже при повторной оценке архива. Проверена одна геометрия смены карты до начала движения. [Проверка памяти](results/planning/archive-summary.csv)

## Запуск

Python 3.10+ и NumPy 2.x. Matplotlib нужен для графиков. Из корня репозитория в Bash или Zsh выполните:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m unittest discover -s tests -v
python -m experiments.reference_study
python -m experiments.reference_plots
python -m experiments.planning
python -m experiments.planning_report
python -m experiments.archive
python -m experiments.replays
python -m presentation.figures
python presentation/update_tables.py
```

Команды запускают серии последовательно. `reference_study` и `planning` по умолчанию используют один процесс. Результаты записываются в [results/reference](results/reference) и [results/planning](results/planning), графики и записи для показа — в [presentation](presentation). Для быстрого пересчёта таблиц слайдов достаточно последней команды и сохранённых CSV. Для отдельной сверки промежуточных шагов с Octave см. [проверку переноса](experiments/reference.md#проверка-переноса).

## Своя задача

```python
from gsais import ReferenceConfig, minimize

result = minimize(
    lambda x: (x[0] - 0.4)**2 + (x[1] + 1.5)**2,
    [(-3, 3), (-4, 4)],
    max_evals=5000,
    seed=21,
    config=ReferenceConfig(),
)
print(result.x, result.value, result.evaluations)
```

Задайте по одной паре границ на координату. Значения функции должны быть конечными. Для пакетной функции формы `(n, d) → (n,)` передайте `vectorized=True`. В `result.trace[i]` хранится лучшее значение после `i+1` оценок. `ReferenceConfig(fix_mutation=True)` включает Modified. Прежняя реконструкция по формулам доступна через явный `Config()` и отдельно описана в [архиве экспериментов](experiments/README.md).

## Источники и границы воспроизведения

V. A. Gromov, M. Sohrabi, A. M. Fathollahi-Fard. *No Species Is an Island, Entire of Itself: Genetic Speciation Algorithm with Interplay among Species*. International Journal of Engineering, Transactions B: Applications, 40(5), 1437–1460. Статья принята 28 сентября 2026 года, выпуск датирован маем 2027 года. [DOI](https://doi.org/10.5829/ije.2027.40.05b.13) · [Полный текст ВШЭ](https://www.hse.ru/data/2026/10/19/241792518/GSAIS_IJE_Sohrabi_Majid.pdf)

Reference следует правилам доступной реализации. Объединение шума, роли, коррекция стоимостей и мутации существенно влияют на результат. Для сравнения с одинаковым числом оценок время в расписании мутации заменено долей бюджета. Сохранены [парные прогоны авторского кода в Octave](experiments/author_probe/README.md), [проверка промежуточных состояний](results/reference/stages.csv) и [сопоставление конечных ошибок](results/reference/parity.csv). [Зафиксированный исходный код](https://github.com/Majid-Sohrabi/GSAIS_Novel_Metaheuristics/tree/b3bb56743206ad751b02c228671a37638c751268)
