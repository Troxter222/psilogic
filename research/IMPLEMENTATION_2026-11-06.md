# Реализация рекомендаций: 6 ноября 2026

Пункты 1–4 реализованы как код, локальный синтетический пилот и согласованная
документация. Пункт 5, новое теоретическое исследование, по уточнению
пользователя оставлен отдельным заданием для GPT-6 Astra; другой агент
в рамках этой работы не запускался.

## Результаты

- [Строгий протокол](../benchmark/STRICT_PROTOCOL.md): NLP/ViT, фиксированные
  модели, отдельные tuning/test и seeds, источники/версии/полные настройки,
  явные отказы вместо fallback или изменения batch после OOM.
- [Контроли](../benchmark/fairbench/research_optimizers.py): gamma=0,
  постоянный trust, настоящий сигнал, задержанный trust, две абляции.
  Исследовательские варианты используют scalar backend; производство
  fused-ядра и публичные presets не менялись.
- [CPU-пилот](mechanism/PILOT_2026-11-06.md): 420 tuning + 210 evaluation
  прогонов, шесть сценариев и семь методов. Результаты предварительные;
  преимущества общего назначения они не устанавливают.
- [ROADMAP](../ROADMAP.md), README и PAPER согласованы с текущей оценкой
  доказательств. Масштабирование следует после проверки механизма.
- [Промпт для автономного GPT-6 Astra](prompts/GPT6_ASTRA_THEORY.md): выполнить
  настоящее теоретическое исследование с доказательством или точным
  отрицательным результатом и проверочными артефактами.

## Фактически выполненные проверки

Среда проверок: Python 3.10, PyTorch 2.13.0+cu130, NumPy 2.2.6.
Для статистических отчётов установлен SciPy 1.15.3; для анализа графиков
в venv добавлен Matplotlib 3.10.9. Это изменения локального окружения.
SciPy также объявлен в dev/benchmark/all extras, чтобы новые проверки
протокола работали при установке соответствующих зависимостей.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_research_protocol.py tests/test_adamw_equivalence.py \
  tests/test_soft_chaos_trust.py tests/test_chaos_warmup.py \
  tests/test_grad_accum.py tests/test_state_dict_migration.py \
  tests/test_preset_source_of_truth.py -q
```

Результат: **46 passed**, exit code 0. Среди них 16 новых проверок:
соответствие production-арифметике, gamma=0 и постоянный trust, задержка и
state_dict, split leakage, полнота выборки окон, JSON/CLI, отсутствие test
во время tuning, OOM без смены batch, отсутствие архитектурного fallback,
сохранность существующего output, CPU-профайлер при доступной CUDA и
принудительный scalar AdamW.

```bash
ruff check psilogic tests benchmark examples research/mechanism
ruff format --check psilogic tests benchmark examples scripts \
  benchmark_nlp_5000_psilogic.py research/mechanism
git diff --check
```

Lint и format check прошли. pyproject.toml отдельно разобран TOML-парсером.
`python research/check_mechanism_identity.py` проверил 24 точных матричных
тождества и оба примера; это не доказательство пользы настоящего детектора.

Полный pytest suite был начат, но остановлен: параллельные проверки и
DDP subprocesses исчерпали доступную RAM/swap. Mypy также был остановлен
вместе с ними и не считается завершённой проверкой. После освобождения
ресурсов необходимые локальные проверки выполнялись последовательно.
Полный DDP/FSDP/DeepSpeed и fused GPU suite не считается проверенным.

## Сквозной smoke test

Команда соответствует инструкции strict-протокола, с дополнительной
минимальной JSON-конфигурацией `{"evaluate_test": true}` для проверки
отложенного test-evaluation. Синтетические NLP и tiny ViT, пять методов,
два tuning-сида и два evaluation-сида; tuning по 5 steps и evaluation по 10.

Локальные артефакты:
`results/strict_smoke_20261106_final/`; журнал:
`tmp/strict_smoke_20261106_final.log`.

Проверено по JSON/CSV:

- 20 evaluation-прогонов, failed=0.
- 40 resolved run manifests, все с scalar backend.
- Все tuning-прогоны без test-метрик.
- Все evaluation-прогоны содержат test-метрики своей задачи.
- Семейства сравнений: 4 primary и 4 trust-control comparisons.
- Actual steps: 5 для tuning, 10 для evaluation.

Две ранние попытки выявили CPU/CUDA-профайлер и недостающий SciPy.
Профайлер исправлен и покрыт тестом; для SciPy добавлена проверка до
начала обучения. Сохранённые ранние попытки не выдаются за успешные.

## Что ещё не выполнено

Реальные GPU-пилоты, подтверждающая матрица и новая теорема не выполнялись.
[Конфигурации](../benchmark/configs/) готовы как шаблоны, но strict NLP
требует полные JSONL-истории и точную ревизию данных. Старый локальный
массив токенов не восстанавливает необходимые границы и provenance.
В окружении нет timm; для реального ViT потребуется установить его и
проверить общую доступную память до запуска. Пилоты держат
`evaluate_test=false`; test разблокируется в отдельном зафиксированном
подтверждающем конфиге. Никакой аренды, оплаты или публикации не выполнялось.
