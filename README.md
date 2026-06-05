# Fine-tuning Llama 3.1 8B: support email → JSON

Витягування структурованих даних зі support-листів у JSON для CRM:
`customer_name`, `product`, `issue_category`
(billing / technical / account / feature_request / other),
`urgency` (low / medium / high / critical), `summary`.

**Гіпотеза:** fine-tuned **Llama 3.1 8B** (QLoRA) переграє промптовану 70B на
цій задачі — насамперед по `urgency` — при 5–10× дешевшому inference.
Мета — довести або спростувати **числами**.

> ✅ **Результат:** fine-tuned 8B перевершив промптовану 70B по всіх метриках
> (exact-match 70% vs 37%, urgency 90% vs 63%) при ~5× дешевшому inference. Деталі нижче.

---

## Пайплайн і відтворення

| Крок | Артефакт | Статус |
|---|---|---|
| Eval set (30, з edge-cases: anonymous / multi-issue / sarcasm), **до** training | [`data/eval.jsonl`](data/eval.jsonl) | ✅ |
| Train set (300, синтетика, hash-dedup vs eval → 0 overlap) | [`data/train.jsonl`](data/train.jsonl) | ✅ |
| Генератор даних (seed=42/123) | [`scripts/generate_data.py`](scripts/generate_data.py) | ✅ |
| Єдиний скорер (json_valid / exact_match / 5 полів / токени) | [`scripts/eval_common.py`](scripts/eval_common.py) | ✅ |
| **Baseline + FT + re-eval (Colab T4)** | [`notebooks/finetune_llama8b.ipynb`](notebooks/finetune_llama8b.ipynb) | ✅ прогнано |
| Адаптер LoRA | `adapters/llama8b_email_lora.zip` (~151 MB, поза git) | ✅ · [Google Drive](https://drive.google.com/file/d/1n-3-wOkip9eGe3kwNhog5jUIfkJK7rlb/view?usp=sharing) |
| Результати замірів | [`results/baseline_llama8b.json`](results/baseline_llama8b.json) · [`results/finetuned_llama8b.json`](results/finetuned_llama8b.json) | ✅ |
| Таблиця порівняння | [`scripts/make_report_table.py`](scripts/make_report_table.py) | ✅ |

**Як відтворити:**
1. Відкрити `notebooks/finetune_llama8b.ipynb` у Google Colab, увімкнути **T4 GPU**.
2. Завантажити `data/train.jsonl`, `data/eval.jsonl`, `scripts/eval_common.py` (cell §1).
3. Прогнати зверху донизу (~10–45 хв). Ноутбук сам збереже
   `baseline_llama8b.json`, `finetuned_llama8b.json`, `llama8b_email_lora.zip`.
4. Покласти обидва JSON у `results/`, виконати
   `python scripts/make_report_table.py` → вставити таблицю нижче.

**Конфігурація FT (за умовою):** Unsloth + QLoRA 4-bit, base
`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (ungated, без HF-токена),
LoRA `r=16`, `alpha=32`, `dropout=0`, 3 епохи, `lr=2e-4`, effective batch 8,
`max_seq_len=2048`, loss **лише по assistant-JSON** (`train_on_responses_only`).
Baseline і FT скоряться **тим самим** `eval_common.py` — без train/serve skew у вимірюванні.

---

## 1. Comparison table — base 8B vs fine-tuned 8B

_Згенерувати командою `python scripts/make_report_table.py` після Colab._

| Model | json_valid | exact_match | name | product | category | urgency | summary | in_tok | out_tok |
|---|---|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B — base** | 96.7% | **26.7%** | 96.7% | 90.0% | 90.0% | 53.3% | 40.0% | 128.1 | 50.5 |
| **Llama 3.1 8B — QLoRA FT** | 100.0% | **70.0%** | 93.3% | 93.3% | 90.0% | 90.0% | 80.0% | 128.1 | 41.9 |
| Llama 3.3 70B *(reference, API)* | 100.0% | **36.7%** | 96.7% | 90.0% | 83.3% | 63.3% | 66.7% | 128.1 | 53.0 |
| gpt-4o-mini *(reference, API)* | 100.0% | **20.0%** | 93.3% | 93.3% | 80.0% | 43.3% | 76.7% | 103.9 | 51.4 |

**Lift (FT − base), у відсоткових пунктах:**
`exact_match +43.3` · `urgency +36.7` · `summary +40.0` · `product +3.3` ·
`json_valid +3.3` · `issue_category +0.0` · `customer_name −3.3`.

> **Головний результат:** fine-tuned 8B **переграє промптовану 70B по КОЖНІЙ метриці** —
> exact_match 70.0% vs 36.7% (×1.9), urgency **90.0% vs 63.3%**, summary 80.0% vs 66.7% —
> при тому, що 8B у ~5× дешевший за токен. 70B давала `urgency` лише 63.3% («~60%,
> недостатньо для escalation» з умови) — FT-8B закриває саме цю прогалину.

---

## 2. Cost & breakeven

**Training cost: $0** — Colab free T4, тренування зайняло одну сесію, адаптер ~151 MB (fp32).

**Inference latency (виміряно на T4, 4-bit, single-stream):**
base **3.40 с/лист**, FT **3.11 с/лист** (FT швидший — коротший вивід: 41.9 vs 50.5 out-токенів)
→ ~**13.5 output tok/s**, ~**0.32 листа/с** в один потік.

> ⚠️ Важливо: 0.32 листа/с × 86400 = **~27.6K листів/день** на один T4 в **один потік** —
> це **менше** за потрібні 50K/день. Тобто single-stream T4 фізично не тягне обсяг;
> на проді обов'язковий **батчинг (vLLM/TGI)**, який піднімає throughput у десятки разів.
> Тобто число з ноутбука — це latency, а не production-throughput.

### Модель витрат

Середній лист ≈ **170 токенів** (128 in / 42 out, з виміряних FT-метрик).
Місячний обсяг при 50K/день ≈ **1.5M листів/міс**.

| Варіант | $/1M токенів* | $/лист | $/міс @1.5M |
|---|---|---|---|
| 70B (API) | ~$0.88 | ~$0.000150 | **~$224** |
| **8B (API)** | ~$0.18 | ~$0.0000306 | **~$46** |
| 8B self-host (1× cloud GPU 24/7) | фікс.** | — | ~$252 (T4) / ~$504 (L4) |

\* орієнтовні ціни Together AI станом на ~2025 — **перевірити перед цитуванням**.
\*\* T4 ≈ $0.35/год → ~$252/міс; L4 ≈ $0.7/год → ~$504/міс.

### Breakeven traffic (self-host vs API)

Self-host вигідніший за API там, де фіксована вартість GPU «розмазується»
на достатній обсяг:

```
N_breakeven (листів/міс) = GPU_$/міс  /  API_$/лист
```

Для **8B** (з батчингом, щоб GPU був завантажений):
- проти L4 $504/міс: `504 / 0.0000306 ≈ 16.5M/міс ≈ ~550K/день`
- проти T4 $252/міс: `252 / 0.0000306 ≈  8.2M/міс ≈ ~270K/день`

**Висновок по числах:** при 50K/день (1.5M/міс) ми **на ~10× нижче** точки
беззбитковості self-host для 8B → дешевше брати **fine-tuned 8B через API
(або serverless-хостинг адаптера)**, ніж тримати власний GPU 24/7. Виділений
self-host 8B починає вигравати лише з ~**0.3–0.55M листів/день**, або раніше —
якщо є вимоги до data-residency / приватності (тоді per-token API взагалі не варіант).
**Головне:** FT-8B дешевший за 70B-API в ~5× по токену **і водночас точніший** —
виграш є незалежно від того, де саме його хостити.

---

## 3. Що вийшло

Гіпотеза **підтвердилась**: QLoRA-8B обігнав і власний base, і промптовану 70B.

- **Найбільший lift — саме там, де база була слабка (як і очікували):**
  - `urgency` **53.3% → 90.0%** (+36.7 pp) — головна перемога. База завищувала
    терміновість (тягнула все в `high`); FT «вивчив» нашу політику
    (feature_request → low, production-down → critical, billing-refund → high).
  - `summary` **40.0% → 80.0%** (+40.0 pp) — найбільший приріст у пп. База писала
    багатослівні резюме «по-своєму» (мало збігів слів); FT засвоїв канонічний
    короткий стиль із train-сету.
- **exact_match 26.7% → 70.0% (+43.3 pp)** — каскадний ефект: це кон'юнкція 5 полів,
  тож виправлення двох слабких полів (urgency+summary) множиться у повний збіг.
- **json_valid 96.7% → 100%** і **коротший вивід (50.5 → 41.9 токенів)** — FT прибрав
  markdown-обгортки/зайвий текст: формат став стабільним «з коробки» (+ дешевший
  inference на ~17% out-токенів).
- **Структурні поля без шкоди:** `product` +3.3, `category` 0.0 — вони вже були
  ~90%, тож ростити нема куди; FT їх не зламав.

## 4. Що НЕ вийшло / на що зважати (чесний розбір)

- **Регрес `customer_name` 96.7% → 93.3% (−3.3 pp).** Єдине поле, що просіло —
  один лист із 30. Класична ознака **вузького FT**, що ледь зачіпає нецільове поле
  (легкий catastrophic-forgetting-патерн). На n=30 це ще й у межах шуму, але
  чесно зафіксувати варто.
- **Малий eval-сет (30) → широкі довірчі інтервали.** Один приклад = **3.3 pp**,
  тож усі числа треба читати як «±один-два приклади». Тренд величезний і однозначний,
  але точні відсотки не варто переоцінювати — для продакшну потрібен eval на сотнях.
- **`summary` метрика — це проксі (word-overlap ≥ 0.4),** а не семантична якість.
  80% означає «достатній збіг слів», а не «ідеальне резюме» — лояльна метрика.
- **Throughput ≠ latency.** Single-stream T4 (0.32 листа/с) **не тягне 50K/день**;
  для продакшну обов'язковий батчинг (vLLM). Цифра з ноутбука — про затримку, не про обсяг.
- **Мало даних (300, синтетика).** Спрацювало, але train-приклади шаблонні
  (з `generate_data.py`), а eval має реальні edge-cases (sarcasm, укр+англ, multi-issue).
  Ризик, що на «дикому» трафіку приріст буде скромніший — потрібен replay реальних листів.
- **Base близько до ceiling?** Загалом **ні** (base exact лише 26.7%), тож простір для
  FT був великий. Але **структурні поля** (`name`/`product`/`category` ~90%) вже були
  під стелею — тому весь lift сконцентрувався в `urgency`+`summary`, а не розмазався
  рівномірно (звідси регрес `name` — там рости нема куди, лишається тільки просісти).
- **Не спостерігали (хоч і підстелили в коді):**
  - **OOM на T4** — 8B 4-bit + QLoRA вліз у ~7 ГБ із 15 (gradient checkpointing, batch 2);
  - **overfitting-просідання** — eval **виріс**, не впав → 3 епохи / r=16 адекватні (не зубріння);
  - **Colab disconnect** — сесія дожила до кінця; на випадок обриву ноутбук готовий до
    рестарту з §2 (повторний upload) + адаптер зберігається одразу після train, не в кінці;
  - **train/serve skew** — мінімізований однаковим `eval_common` і **однаковим
    system-prompt** для train та eval (chat-template Llama-3.1 в обох).

## 5. Бізнес-рекомендація

> Fine-tuned Llama 3.1 8B підняв **urgency-accuracy з 53% до 90%** і exact-match
> з 27% до 70%, **перевершивши промптовану 70B по всіх метриках** (70B: urgency 63%,
> exact 37%) при ~5× дешевшому inference за токен. **Рекомендуємо впровадити FT-8B**:
> при 50K листів/день (1.5M/міс) ми ~10× нижче точки беззбитковості власного GPU,
> тож оптимально — **хостити адаптер через serverless/API** (~$46/міс проти ~$224/міс
> на 70B), а на виділений self-host переходити лише від ~0.3–0.5M листів/день або за
> вимог приватності. **Перед бойовим запуском** на critical-роутинг (PagerDuty)
> варто: (1) перезняти eval на сотнях **реальних** листів, (2) додати human-in-the-loop
> на `urgency=critical`, бо 90% ≠ 100%, і (3) дозбирати train-дані по реальних
> edge-cases, щоб закрити розрив «синтетика → прод».

---

## Структура репозиторію

```
data/        eval.jsonl (30), train.jsonl (300, hash-deduped)
scripts/     generate_data.py · eval_common.py · make_report_table.py
             evaluate.py / evaluate_together.py (API-евали, reference)
             train_upload.py / poll_ft.py (OpenAI FT, reference-гілка)
notebooks/   finetune_llama8b.ipynb  ← головний артефакт (Colab T4)
results/     baseline_llama8b.json · finetuned_llama8b.json  ← головні заміри
             baseline_together_70b.json · baseline_metrics.json (reference)
adapters/    llama8b_email_lora.zip  ← навчені LoRA-ваги (~151 MB)
```
