# VinoDeck

[![CI](https://github.com/Black-Core-Sec/vinodeck/actions/workflows/ci.yml/badge.svg)](https://github.com/Black-Core-Sec/vinodeck/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Black-Core-Sec/vinodeck?display_name=tag)](https://github.com/Black-Core-Sec/vinodeck/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Linux%20x86__64-informational)](https://github.com/Black-Core-Sec/vinodeck/releases/latest)

### Local AI, docked. · Локальный ИИ — у вас на палубе.

**VinoDeck** — настольный пункт управления [OpenVINO Model Server](https://github.com/openvinotoolkit/model_server)
в Docker: каталог готовых моделей с Hugging Face, локальная библиотека, запуск инференса на CPU / Intel GPU / NPU
в один клик и встроенная песочница для чата и эмбеддингов через локальный OpenAI-совместимый API
(`http://127.0.0.1:8000/v1`).

Приложение для Linux (Manjaro / Arch, x86_64), написано с нуля на Python + PySide6 и поставляется одним файлом
**AppImage**: внутри уже есть Python, Qt и шрифты, из зависимостей нужен только Docker. Интерфейс на русском и
английском языках, тёмная и светлая темы. Готовый сервер подключается к Open WebUI, Continue, Cline и любому
другому OpenAI-совместимому клиенту.

> Идейный ориентир — [VarCode-ai/ovms-manager](https://github.com/VarCode-ai/ovms-manager); исходный код и интерфейс
> VinoDeck оригинальные. Проект независимый и не связан с Intel или проектом OVMS.

![Сервер](screenshots/01-server.png)

## Содержание

- [Возможности](#возможности)
- [Быстрый старт](#быстрый-старт)
- [Релизы и версионирование](#релизы-и-версионирование)
- [Подготовка Docker в Manjaro](#подготовка-docker-в-manjaro)
- [Как это работает](#как-это-работает)
- [Скриншоты](#скриншоты)
- [Подключение Open WebUI и других клиентов](#подключение-open-webui-и-других-клиентов)
- [Сборка из исходников](#сборка-из-исходников)
- [Тесты](#тесты)
- [Переменные окружения и параметры запуска](#переменные-окружения-и-параметры-запуска)
- [Структура проекта](#структура-проекта)
- [Решение проблем](#решение-проблем)
- [Лицензии](#лицензии)

## Возможности

### Сервер

- Развёртывание из нескольких локальных моделей одновременно: для каждой строки выбираются модель, ускоритель
  (`CPU`, `GPU`, `NPU`, `MULTI`) и API ID.
- Кнопки **Запустить сервер / Остановить / Перезапустить**, переключатели «Только localhost» и «Подробный журнал»,
  проверка API и просмотр журнала контейнера.
- Карточка **Ресурсы и ускорители**: системная RAM и видеопамять GPU (выделенная VRAM или общая память для
  встроенной графики), суммарный вес выбранных моделей, оценка размещения с учётом выбранных ускорителей и
  фиксированного KV-кэша, обнаруженные Intel GPU / NPU и рекомендация режима. Для встроенного GPU и NPU
  используется формулировка «общая память GPU»: физически это та же системная RAM.
- Определение ОС и ускорителей: приложение само находит `/dev/dri` и `/dev/accel`, добавляет устройства в контейнер
  и нужные группы доступа.
- Панель **Консоль** внизу окна показывает выполняемые команды Docker и ход загрузки моделей, её можно свернуть.

### Спекулятивное декодирование и возможности OpenVINO

Кнопка **«Параметры OpenVINO»** (ползунки) в строке LLM/VLM-модели открывает диалог генерации:

- **MTP (Multi-Token Prediction)** — если в папке модели есть `openvino_mtp_model.xml`, VinoDeck включает встроенную
  голову предсказания; отдельная черновая модель не нужна.
- **DFlash / EAGLE3 / DSpark / Fast Draft** — выберите папку черновой модели из локальной библиотеки (в ней должен
  быть `openvino_model.xml`); OVMS сам определяет стратегию по файлам. Для черновой модели можно указать отдельное
  устройство (`CPU`, `GPU`, `NPU`).
- **KV-кэш и пакетная обработка** — точность `u8` / `u4`, кэширование префиксов, `dynamic_split_fuse`,
  `max_num_seqs`, `max_num_batched_tokens` и фиксированный размер KV-кэша. `max_num_batched_tokens` выбирается
  из выпадающего списка из 10 значений от `8192` до `81920` с шагом `8192` (по умолчанию **32768**) — этого достаточно для длинных
  системных промптов coding-агентов (OpenCode и др.); сырой лимит OVMS по умолчанию — всего 256 токенов.
- **Рассуждения и инструменты** — парсеры reasoning (`qwen3`, `gemma4`, `gptoss`, `onyx`, `minicpm5`, `lfm2`,
  `devstral`) и tool-calling (`llama3`, `hermes3`, `phi4`, `mistral`, `qwen3coder` и др.), управляемая генерация
  вызовов инструментов.
- **MoE и пайплайн** — выгрузка экспертов MoE на диск (`offload_moe_ratio`), тип пайплайна
  (`LM`, `LM_CB`, `VLM`, `VLM_CB`, `OMNI`).

Выбранные параметры проверяются, записываются в `LLMCalculatorOptions` графа и отображаются сводкой в строке модели;
для их применения перезапустите сервер. В «Песочнице» доступны параметры запроса: число черновых токенов
(`num_assistant_tokens`) и древовидная генерация EAGLE3 (`branching_factor`, `tree_depth`). Возможности требуют
образа OVMS с поддержкой спекулятивного декодирования (см. документацию `openvinotoolkit/model_server`).

### Возможности моделей и память GPU

- **Бейджи возможностей** показываются в карточках и панели деталей библиотеки, в каталоге (до скачивания) и в
  строках моделей на странице сервера:
  - **MTP** — в папке модели найден `openvino_mtp_model.xml` (точный маркер OVMS);
  - **DFlash**, **EAGLE3**, **Fast Draft** — стратегия черновой модели определяется по метаданным `rt_info` в
    `openvino_model.xml` или по имени папки/репозитория; для MTP из каталога используется список файлов репозитория;
  - **Vision**, **Reasoning**, **Tools**, **Context N K** — эвристика по названию, тегам Hugging Face, `config.json`
    и шаблону чата. В подсказке к бейджу честно указано, что это оценка по метаданным, а не гарантия.
- **Оценка памяти** учитывает и RAM, и память GPU: для дискретной видеокарты читается `lmem_total_bytes` /
  `mem_info_vram_total` из sysfs DRM, для встроенной графики и NPU показывается общая системная память. В оценку
  входят веса модели с запасом 25% и (на странице сервера) фиксированный размер KV-кэша из параметров OpenVINO.
  Если объём определить не удалось, выводится «VRAM неизвестна».

### Каталог моделей

- Каталог готовых OpenVINO-моделей с Hugging Face: вкладки **Официальные OpenVINO** и **Сообщество**, поиск,
  фильтры по категориям (LLM / Чат, Эмбеддинги, Реранжирование, Речь в текст, Текст в речь, Компьютерное зрение и
  др.), точности (INT4, INT8, FP16…) и сортировка.
- Карточка модели: размер загрузки, бейджи возможностей (MTP, DFlash/EAGLE3/Fast Draft, Vision, Reasoning, Tools,
  контекст), оценка потребления RAM и памяти GPU с вердиктом «помещается», задача OVMS, число скачиваний и дата
  обновления.
- Загрузка выполняется официальным образом OVMS (`--pull`), поэтому файлы сразу конвертируются в OpenVINO IR и
  оптимизируются; прогресс виден в таблице и в консоли.
- Модели, которые уже есть в локальной библиотеке, помечаются зелёной галочкой **«В библиотеке»** в таблице и
  бейджем в панели деталей, а кнопка загрузки меняется на **«Скачать заново»**. Метка обновляется после загрузки и
  при возврате в каталог, если модель удалили из библиотеки.
- Кнопка **Свой репозиторий**: можно скачать произвольную модель с Hugging Face по `author/name` или ссылке.
- Каталог кэшируется на 6 часов; при лимитах Hugging Face используется сохранённый кэш. Для приватных/закрытых
  моделей достаточно задать `HF_TOKEN` в окружении перед запуском приложения.

### Конвертер моделей

Страница **«Конвертер»** превращает обычные модели в OpenVINO IR для OVMS. Инструменты преобразования
(`optimum-cli`, OpenVINO, Transformers и CPU PyTorch) живут в отдельном образе
`ghcr.io/black-core-sec/vinodeck-converter:<версия>` и не входят ни в AppImage, ни в образ OVMS.

- **Источники:** локальная папка с HF-моделью (`config.json`), локальный `.gguf`, репозиторий Hugging Face по
  ссылке или `org/model` (с ревизией `@branch` и подпапкой `/tree/<revision>/<subfolder>`), прямая ссылка на
  GGUF-файл в Hugging Face и репозиторий HF с GGUF-файлами. Если в репозитории несколько GGUF, укажите нужный файл.
- **Результат:** папка `models/OpenVINO/<имя>-ov` с OpenVINO IR, токенизатором и метаданными
  `vinodeck_conversion.json`. Публикация атомарная: сборка идёт в скрытой `.vinodeck-tmp`, существующие модели
  никогда не перезаписываются.
- **Параметры:** задача определяется автоматически (`optimum-cli` по метаданным) или выбирается вручную; формат
  весов по умолчанию — **INT4** (также INT8, FP16, BF16, FP32), для INT4/INT8 доступны размер группы и доля INT4.
  Рекомендуется INT4 для чат-моделей, INT8/FP16 — если модель не поддерживает INT4. Модели без safetensors с
  весами `.bin`/`.pt` по умолчанию отклоняются; для доверенных старых моделей можно явно включить переключатель
  **«Разрешить веса pickle»**, но файлы pickle могут выполнять произвольный код.
- **GGUF:** поддерживаются текстовые LLM-архитектуры, которые умеет загружать Transformers. GGUF распаковывается
  в FP16 HF-папку и повторно квантуется выбранным форматом, поэтому точность может отличаться от исходного
  квантования — интерфейс и журнал об этом предупреждают. VLM/мультимодальные GGUF, неизвестные архитектуры и
  файлы без метаданных токенизатора отклоняются с понятной ошибкой; для них используйте исходный репозиторий HF.
- **Запуск и безопасность:** образ скачивается по требованию кнопкой **«Подготовить конвертер»**; первый pull
  большой, потому что содержит PyTorch CPU. Свой образ или зеркало задаются в **Настройках** → «Образ конвертера».
  Локальный источник монтируется только для чтения, локальные задачи запускаются с `--network none`,
  `trust_remote_code` отключён, `HF_TOKEN` передаётся в контейнер только как имя переменной окружения, веса
  сохраняются в safetensors. Если для выбранной задачи OVMS нужен OpenVINO-токенизатор или детокенизатор, а
  `optimum-cli` не смог их построить, конвертация завершается понятной ошибкой, а не создаёт заведомо нерабочую
  модель. В образ не входит `torchaudio`: Speech-to-Text и Text-to-Speech экспортируются через Transformers, но
  модели, которым `torchaudio` нужен для загрузки аудио-компонентов, могут не преобразоваться. Прогресс, журнал,
  отмена и история задач хранятся в `~/.local/share/vinodeck/conversions/`; перед стартом проверяется свободное
  место и выводится предупреждение, если сервер уже запущен. После завершения модель можно открыть в папке или
  сразу добавить в развёртывание.

### Локальная библиотека

- Все модели в папке моделей (`~/models` по умолчанию): размеры, категория, точность, API ID, файлы, дата изменения,
  бейджи возможностей и оценка размещения в RAM и памяти GPU.
- Сводка: количество моделей, занятое место, свободное место на диске.
- Действия: **Использовать в сервере** (добавить в развёртывание), открыть папку, удалить модель (с подтверждением и
  защитой от удаления вне библиотеки).

### Песочница

- **Чат** с потоковым выводом токенов, сворачиваемыми «Рассуждениями» (для reasoning-моделей), настройкой
  температуры и максимального числа токенов, остановкой генерации, копированием ответов и историей диалога.
- **Спекулятивное декодирование**: число черновых токенов (`num_assistant_tokens`) и древовидная генерация EAGLE3
  (`branching_factor`, `tree_depth`) для моделей, развёрнутых с MTP или черновой моделью.
- **Эмбеддинги**: ввод двух текстов, косинусное сходство, словесная оценка («Очень близкий смысл» и т. п.) и
  превью векторов.
- **Тест скорости**: вкладка «Скорость» несколько раз отправляет один промпт выбранной LLM/VLM при температуре 0 и
  показывает токены в секунду (с учётом времени до первого токена и после него), среднее время до первого токена
  (TTFT), количество токенов запроса и ответа, общее время и результаты каждого запуска. Для потоковых ответов
  запрашивается `stream_options.include_usage`; если сервер не вернул `usage`, токены оцениваются по числу
  потоковых чанков и помечаются знаком «≈». Скорость и токены также показываются в метаданных ответов чата.
- **Генерация изображений**: вкладка «Картинки» для моделей категории `image` (FLUX, Stable Diffusion и др.)
  через `POST /v1/images/generations`: промпт, негативный промпт, размер (`auto` или `ШxВ`), число шагов,
  guidance, сид, предпросмотр результата и сохранение в PNG. Если в развёртывании нет модели генерации
  изображений, вкладка подсказывает добавить её на странице «Сервер».

### Настройки

- Тема оформления: **Тёмная** (по умолчанию), **Светлая**, **Системная**; язык: **Системный**, **English**,
  **Русский** — применяются сразу.
- Проверка среды выполнения (Docker, с запасным вариантом Podman), подсказки по установке.
- Образ OVMS: выбор из списка или свой (`openvino/model_server:latest-gpu`, `:latest`, конкретная версия), проверка
  наличия локально и загрузка.
- Порт по умолчанию, публикация только на `127.0.0.1`, папка моделей, расположение данных и очистка кэша.

## Быстрый старт

Готовый AppImage приложен к релизу: **[Releases → последний релиз](https://github.com/Black-Core-Sec/vinodeck/releases/latest)**
(`VinoDeck-<версия>-x86_64.AppImage`, ≈ 75 МБ, и файл `.sha256` рядом; для 1.5.5 — `VinoDeck-1.5.5-x86_64.AppImage`).
Скачайте его или возьмите локальную сборку из `dist/`:

```bash
sha256sum -c VinoDeck-1.5.5-x86_64.AppImage.sha256   # при желании проверьте целостность
chmod +x VinoDeck-1.5.5-x86_64.AppImage
./VinoDeck-1.5.5-x86_64.AppImage
```

Для запуска AppImage в Manjaro нужен FUSE 2 (`sudo pacman -S fuse2`). Если FUSE нет или он недоступен, запустите
AppImage в режиме распаковки — приложению это не мешает:

```bash
./VinoDeck-1.5.5-x86_64.AppImage --appimage-extract-and-run
# или
APPIMAGE_EXTRACT_AND_RUN=1 ./VinoDeck-1.5.5-x86_64.AppImage
```

Полезные параметры: `--version` (показать версию), `--page server|catalog|library|converter|playground|settings` (открыть
раздел при старте), `--debug` (дублировать консоль приложения в stderr).

Первый сценарий работы:

1. Убедитесь, что Docker запущен (см. следующий раздел).
2. Откройте **Каталог моделей**, выберите модель (например, `Qwen3-0.6B-int4-ov`) и нажмите **Скачать** — OVMS
   загрузит и сконвертирует её в `~/models`. Либо нажмите **Свой репозиторий** и укажите `author/repo`.
3. Перейдите в **Сервер**: модель уже в списке развёртывания. Выберите ускоритель (если Intel GPU/NPU не найден —
   останется CPU). При желании задайте в строке модели **алиас** (например, `llm_model`) — он станет её API ID и
   сохранится при замене модели, так что настройки агента для кодинга менять не придётся. Нажмите
   **Запустить сервер**. Если сервер уже работает, после изменения алиаса или состава моделей кнопка
   **Запустить сервер** меняется на **Перезапустить сервер** — нажмите её, чтобы применить новый API ID.
4. Когда статус станет «Работает», откройте **Песочницу** и напишите сообщение. Или нажмите **Проверить API** на
   странице сервера, чтобы увидеть готовые адреса и примеры для Open WebUI и `curl`.
5. Для coding-агентов (OpenCode, Cline, Roo Code и др.) укажите в их конфигурации `baseURL`
   `http://127.0.0.1:8000/v1` и API ID/алиас модели. Если агент отклоняет длинный промпт с ошибкой
   `Input length exceeds pipeline capabilities`, откройте **Параметры OpenVINO** → **KV cache and batching** →
   **Max batched tokens** и убедитесь, что выбрано значение не меньше длины промпта (по умолчанию — `32768`).

Чтобы закрепить приложение в меню рабочего стола, можно распаковать AppImage и поставить ярлык:

```bash
mkdir -p ~/.local/bin ~/.local/share/applications ~/.local/share/icons/hicolor/512x512/apps
./VinoDeck-1.5.5-x86_64.AppImage --appimage-extract
install -m 755 squashfs-root/AppRun ~/.local/bin/vinodeck   # AppRun сам находит соседние файлы
cp squashfs-root/vinodeck.png ~/.local/share/icons/hicolor/512x512/apps/vinodeck.png
cp squashfs-root/vinodeck.desktop ~/.local/share/applications/vinodeck.desktop
# при необходимости поправьте Exec= в .desktop на полный путь к ~/.local/bin/vinodeck
update-desktop-database ~/.local/share/applications 2>/dev/null || true
```

(Либо просто установите [AppImageLauncher](https://github.com/TheAssassin/AppImageLauncher), если он у вас есть.)

## Подготовка Docker в Manjaro

```bash
sudo pacman -S --needed docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
# перезайдите в сеанс (или выполните newgrp docker), затем проверьте:
docker run --rm hello-world
```

Приложение работает с Docker из-под вашего пользователя (контейнеры запускаются с вашими UID/GID, чтобы файлы в
`~/models` оставались вашими). Если Docker не установлен, но есть Podman (`sudo pacman -S podman`), VinoDeck
автоматически использует его как запасной вариант; для Podman контейнеры запускаются от root внутри контейнера.

**Ускорители Intel.** Для GPU и NPU нужны ядро с драйверами i915/xe и устройство `/dev/dri` (GPU) или `/dev/accel`
(NPU), а также пакеты `intel-compute-runtime` / `intel-level-zero` из репозиториев Manjaro. Приложение само
обнаружит устройства и передаст их в контейнер; если ускоритель недоступен, в списке останется «Только CPU».
Образ по умолчанию `openvino/model_server:latest-gpu` включает поддержку CPU, Intel GPU и NPU.

## Как это работает

- **Модели.** Папка моделей по умолчанию — `~/models` (меняется в настройках). Внутри — структура
  `author/model-name`, как её создаёт OVMS `--pull`/`--configure`. В библиотеке распознаются модели с `graph.pbtxt`
  (MediaPipe-графы: LLM, эмбеддинги, ASR и др.), OpenVINO IR (`*.xml` + `*.bin`) и чекпоинты, для которых OVMS умеет
  сгенерировать граф через `--configure`.
- **Развёртывание.** При старте сервера VinoDeck собирает `config.json` в
  `~/.local/share/vinodeck/deployment`: копирует графы моделей с подставленным устройством (`graph-N.pbtxt`),
  патчит `target_device` у IR-моделей или готовит symlink-представление и запускает `ovms --configure` для
  чекпоинтов. Имя модели в `config.json` (оно же API ID) берётся из имени папки; если в строке модели задан
  алиас, используется он — например, `llm_model` остаётся неизменным при переключении с одной LLM на другую.
  В `LLMCalculatorOptions` также записывается `max_num_batched_tokens` (по умолчанию `32768`, если не выбрано
  другое значение), чтобы OVMS не ограничивал входящие запросы своим дефолтом в 256 токенов.
  В контейнер монтируются две папки: модели — в `/models`, развёртывание — в `/deployment` (оба монтирования с
  суффиксом `:z` для SELinux-систем).
- **Контейнер.** Имя управляемого контейнера — `vinodeck-server`, метки `vinodeck.managed=true`,
  `vinodeck.role=server`. Наружу публикуется только REST-порт (по умолчанию `8000`); при включённом «Только
  localhost» он привязан к `127.0.0.1`. Загрузка моделей идёт одноразовыми контейнерами `vinodeck-pull-*`, а
  конвертация — одноразовыми `vinodeck-converter-*` из отдельного образа с `optimum-cli` и OpenVINO.
- **API.** Используется стандартный префикс OpenAI `/v1` (OVMS также принимает устаревший `/v3`):
  `GET /v1/models`, `POST /v1/chat/completions`
  (SSE-поток, при необходимости с `stream_options.include_usage`), `POST /v1/embeddings`,
  `POST /v1/images/generations` для генерации изображений, а также `GET /v2/models/<name>/ready` для проверки
  готовности. Ключ API не требуется.
- **Данные.** Настройки — `~/.config/vinodeck/state.json`, кэш каталога, размеров и конвертера —
  `~/.cache/vinodeck/`, развёртывание — `~/.local/share/vinodeck/deployment/`, задачи конвертера —
  `~/.local/share/vinodeck/conversions/`. Все пути учитывают `XDG_*` и могут быть переопределены переменными
  окружения (см. ниже).

## Релизы и версионирование

- **Версии** следуют [Semantic Versioning](https://semver.org/lang/ru/) (`MAJOR.MINOR.PATCH`), история изменений —
  в [CHANGELOG.md](CHANGELOG.md) в формате Keep a Changelog. Текущая версия — **1.5.5**.
- **Единственный источник версии** — `__version__` в `src/vinodeck/__init__.py`; `pyproject.toml` читает его
  динамически, `vinodeck --version` печатает «VinoDeck 1.5.5». Тест `tests/test_versioning.py` проверяет, что это
  корректный SemVer и что в `CHANGELOG.md` есть раздел для текущей версии.
- **Выпуск новой версии:**

  ```bash
  # 1. опишите изменения в разделе [Unreleased] файла CHANGELOG.md
  # 2. поднимите версию — скрипт обновит __init__.py и CHANGELOG, сделает коммит и тег vX.Y.Z
  python tools/bump_version.py minor        # или patch / major / 1.3.0; есть --dry-run, --no-git, --push
  git push --follow-tags origin main
  ```

  Либо коротко: `make release VERSION=1.5.5 && git push --follow-tags origin main`.
- **GitHub Actions:**
  - [`ci.yml`](.github/workflows/ci.yml) — на каждый push в `main` и pull request: тесты на Python 3.12 и 3.13
    (offscreen Qt), проверка синтаксиса Python/shell и версии пакета;
  - [`release.yml`](.github/workflows/release.yml) — по тегу `v*`: сверяет тег с версией пакета, прогоняет тесты,
    собирает AppImage и публикует GitHub Release с вложенными `VinoDeck-<версия>-x86_64.AppImage` и `.sha256`.
- **Git-теги:** аннотированные, вида `v1.0.0`.
- **Участие в разработке:** см. [CONTRIBUTING.md](CONTRIBUTING.md); шаблоны issue и pull request лежат в
  `.github/`.

## Скриншоты

Все скриншоты сделаны в работающем приложении с настоящим Docker, OVMS и тремя реальными моделями
(`Qwen3-0.6B-int4-ov`, `Qwen3-Embedding-0.6B-int8-ov`, `whisper-tiny-int8-ov`) на CPU.

| Сервер | Каталог моделей |
| --- | --- |
| ![Сервер](screenshots/01-server.png) | ![Каталог](screenshots/02-catalog.png) |

| Локальная библиотека | Песочница: чат |
| --- | --- |
| ![Библиотека](screenshots/03-library.png) | ![Чат](screenshots/04-playground-chat.png) |

| Песочница: эмбеддинги | Настройки |
| --- | --- |
| ![Эмбеддинги](screenshots/05-playground-embeddings.png) | ![Настройки](screenshots/06-settings.png) |

Светлая тема:

![Светлая тема](screenshots/07-server-light.png)

## Подключение Open WebUI и других клиентов

VinoDeck показывает готовые адреса в карточке **Endpoint** и после нажатия **Проверить API**.

- **Адрес API:** `http://127.0.0.1:8000/v1` (порт и доступность извне — в настройках и на странице сервера).
- **API-ключ:** любой непустой (например, `0` или `ovms`), OVMS его не проверяет.
- **Имена моделей:** API ID из карточки Endpoint / списка моделей (например, `Qwen3-0.6B-int4`). Если для
  модели задан алиас (например, `llm_model`), используется он и остаётся тем же при смене модели в
  развёртывании — клиентам достаточно указать `"model": "llm_model"`. Если запросы отклоняются с
  `Input length exceeds pipeline capabilities: N > 256`, увеличьте `max_num_batched_tokens` в **Параметры
  OpenVINO** → **KV cache and batching** (по умолчанию уже `32768`) и перезапустите сервер.

Примеры `curl`:

```bash
curl http://127.0.0.1:8000/v1/models

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" -d '{
    "model": "Qwen3-0.6B-int4",
    "messages": [{"role": "user", "content": "Привет! Кто ты?"}],
    "max_tokens": 128
  }'

curl http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" -d '{
    "model": "Qwen3-Embedding-0.6B-int8",
    "input": ["кошка спит", "кот дремлет"]
  }'
```

**Open WebUI в Docker.** Возможны два варианта:

1. *Быстрый (локальный)* — запустить Open WebUI в сети хоста, тогда ему доступен `127.0.0.1:8000` при включённом
   «Только localhost»:

   ```bash
   docker run -d --name open-webui --network=host \
     -e OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
     -e OPENAI_API_KEY=0 \
     -v open-webui:/app/backend/data \
     ghcr.io/open-webui/open-webui:main
   ```

2. *Через bridge-сеть* — отключите переключатель **Только localhost** на странице «Сервер» и запустите Open WebUI
   с доступом к хосту:

   ```bash
   docker run -d --name open-webui -p 3000:8080 \
     --add-host=host.docker.internal:host-gateway \
     -e OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 \
     -e OPENAI_API_KEY=0 \
     -v open-webui:/app/backend/data \
     ghcr.io/open-webui/open-webui:main
   ```

В самом Open WebUI: **Admin Settings → Connections → OpenAI API** — адрес и ключ уже будут подставлены из
переменных окружения. Для других клиентов (Continue, Cline, Open WebUI в Flatpak и т. д.) укажите тот же базовый
URL `.../v1` и любое имя модели из списка.

> Отключая «Только localhost», вы публикуете API на всех сетевых интерфейсах машины (порт будет доступен из
> локальной сети). Включайте это осознанно.

## Сборка из исходников

Для запуска из репозитория достаточно Python 3.10+ (проверено на 3.14), PySide6-Essentials и requests:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh                       # или: PYTHONPATH=src python -m vinodeck
```

Сборка AppImage (Linux x86_64):

```bash
python -m venv /tmp/vinodeck-build-venv
/tmp/vinodeck-build-venv/bin/pip install -r requirements-dev.txt
PATH="/tmp/vinodeck-build-venv/bin:$PATH" \
PYINSTALLER=/tmp/vinodeck-build-venv/bin/pyinstaller \
  bash packaging/build-appimage.sh
```

Или просто `make appimage` в активированном окружении с `requirements-dev.txt`.

Скрипт собирает `dist/VinoDeck-<версия>-x86_64.AppImage` и файл `.sha256`. При первом запуске он скачивает
`appimagetool` (нужны `curl`, `mksquashfs` из `squashfs-tools` и сеть); сам `appimagetool` запускается с
`APPIMAGE_EXTRACT_AND_RUN=1`, поэтому FUSE на машине сборки не требуется. Внутрь AppImage попадают Python,
PySide6 (Qt Core/Gui/Widgets/Svg), requests, локализация `ru.json`, шрифты Inter и JetBrains Mono, иконки.

Образ конвертера собирается отдельно из `containers/converter/Dockerfile` (нужен Docker и сеть для загрузки
Python-зависимостей):

```bash
containers/converter/build.sh
# или с собственным тегом:
containers/converter/build.sh registry.example/vinodeck-converter:dev
```

Релизный workflow публикует по тегу `v*` и AppImage, и образ
`ghcr.io/black-core-sec/vinodeck-converter:<версия>`.

## Тесты

```bash
python -m pytest tests
```

Набор тестов работает полностью офлайн (GUI — в `QT_QPA_PLATFORM=offscreen`, каждый тест получает
временные каталоги настроек/кэша/данных):

- `tests/test_core.py` — настройки и их нормализация, таксономия моделей, сканирование библиотеки и поиск уже
  установленных моделей каталога, оценка
  аппаратных ускорителей, команды Docker/Podman, разбор прогресса загрузки, генерация развёртывания (графы,
  IR, `--configure`), нормализация и сводка параметров OpenVINO, патчинг `LLMCalculatorOptions`, проверка
  MTP/DFlash, манифест, согласованность имени и упаковки (VinoDeck / `vinodeck`), определение возможностей моделей
  (маркеры `rt_info`, MTP, эвристики), чтение VRAM из sysfs и оценка размещения по ускорителям;
- `tests/test_hf_catalog.py` — нормализация каталога Hugging Face, кэширование, устаревший кэш при лимитах,
  размеры моделей и возможности из списка файлов репозитория (сеть замокана);
- `tests/test_api_client.py` — клиент OVMS против локального тестового HTTP-сервера: SSE-поток, `reasoning_content`,
  UTF-8 без charset, `extra_body` для спекулятивного декодирования, `stream_options.include_usage`, TTFT и оценка
  токенов по чанкам, агрегация теста скорости, генерация изображений (`b64_json`, параметры запроса и ошибки),
  отмена, эмбеддинги, ошибки, ожидание готовности;
- `tests/test_converter.py` — разбор и валидация источников (папка, GGUF, ссылки и ID Hugging Face), имена и
  планы конвертации, сохранение задач и запросов, проверка свободного места, запуск конвертера с подменённым
  runtime (успех, ошибка, отмена, запрет перезаписи), команда Docker-контейнера и вспомогательные функции
  wrapper-скрипта (выбор задачи, проверка метаданных GGUF, предупреждение о повторном квантовании, HF-источники);
- `tests/test_i18n.py` — полнота русского каталога (каждая строка `tr(...)` переведена, плейсхолдеры совпадают),
  переключение языка;
- `tests/test_gui.py` — дымовые тесты интерфейса: все шесть страниц, темы, русский язык, выбор модели в каталоге,
  офлайн-песочница, диалог «Параметры OpenVINO» (MTP, черновая модель, валидация), сводка параметров в строке
  сервера, бейджи возможностей и VRAM в библиотеке, каталоге и на сервере, метка «В библиотеке» в каталоге,
  обновление устаревшего кэша деталей ради бейджа MTP и перенос бейджей в широкой панели деталей,
  параметры спекулятивного декодирования в песочнице, тест скорости и генерация изображений в песочнице,
  настройки, снимок окна;
- `tests/test_versioning.py` — SemVer-версия как единственный источник, динамическая версия в `pyproject.toml`,
  синхронность `CHANGELOG.md`, `tools/bump_version.py` (patch/minor/major, dry-run, коммит и тег, ошибки ввода),
  наличие CI/release-workflow.

Дополнительно при разработке выполнялись живые прогоны с настоящим Docker и OVMS (запуск сервера с тремя
моделями, чат, эмбеддинги, остановка) — именно они дали скриншоты выше. Генерация изображений и тест скорости
проверены офлайн-тестами с подменённым HTTP-сервером OVMS и подменёнными ответами API.

## Переменные окружения и параметры запуска

| Переменная | Назначение | По умолчанию |
| --- | --- | --- |
| `VINODECK_CONFIG_DIR` | Каталог настроек (`state.json`) | `~/.config/vinodeck` (с учётом `XDG_CONFIG_HOME`) |
| `VINODECK_CACHE_DIR` | Кэш каталога HF, размеров, QSS-стрелок | `~/.cache/vinodeck` (с учётом `XDG_CACHE_HOME`) |
| `VINODECK_DATA_DIR` | Каталог данных; развёртывание в `deployment/` | `~/.local/share/vinodeck` (с учётом `XDG_DATA_HOME`) |
| `VINODECK_MODELS_DIR` | Папка моделей при первом запуске (или `OPENVINO_MODELS_DIR`) | `~/models` |
| `VINODECK_START_TIMEOUT` | Сколько секунд ждать загрузки моделей при старте сервера | `600` |
| `HF_TOKEN` | Токен Hugging Face для приватных/лимитируемых моделей (передаётся в контейнеры загрузки и конвертера по имени переменной) | — |
| `VINODECK_RUNTIME` | Принудительно указать бинарник Docker/Podman (например, `podman`) | автоопределение |
| `VINODECK_BUILD_DIR` | Каталог сборки AppImage (для `packaging/build-appimage.sh`) | `${TMPDIR:-/tmp}/vinodeck-build` |
| `APPIMAGETOOL` | Путь к `appimagetool` (скачивается автоматически при отсутствии) | `${TMPDIR:-/tmp}/appimagetool-x86_64.AppImage` |

Параметры командной строки: `--version`, `--page <раздел>`, `--debug`.

## Структура проекта

```text
src/vinodeck/
  __init__.py       имя приложения, APP_ID и единственный источник версии __version__
  app.py            точка входа, CLI, загрузка шрифтов и иконки
  main_window.py    окно, боковая панель, опрос статуса, центр задач, консоль, тосты
  pages/            server.py, catalog.py, converter.py, library.py, playground.py, settings.py, base.py
  runtime.py        Docker/Podman: команды pull/server/converter, разбор ошибок и прогресса
  converter.py      источники, планы, задачи и запуск конвертера в Docker
  converter_runtime.py  задача Qt с отменой контейнера конвертера
  deployment.py     генерация config.json и патчинг графов/IR
  hf_catalog.py     клиент Hugging Face, кэш каталога и размеров
  api_client.py     OpenAI-совместимый клиент OVMS (SSE-чат, эмбеддинги, изображения, метрики скорости, готовность)
  models.py         сканирование и классификация локальных моделей
  capabilities.py   определение возможностей моделей: MTP, DFlash/EAGLE3, Vision, Reasoning, Tools, контекст
  hardware.py       CPU/RAM/VRAM, Intel GPU/NPU, оценка размещения моделей
  server_state.py   снимок состояния сервера и развёртывания
  config.py         настройки и XDG-пути
  i18n.py + locale/ru.json   локализация (842 строки)
  theme.py, widgets.py, icons.py, resources.py, tasks.py, util.py
assets/             иконка, шрифты Inter и JetBrains Mono (OFL)
packaging/          spec PyInstaller, AppRun, .desktop, build-appimage.sh
containers/converter/  Dockerfile, requirements.txt, wrapper и build.sh образа конвертера
tools/              bump_version.py — подъём версии, CHANGELOG, коммит и тег
tests/              pytest-набор (backend, каталог, API, конвертер, локализация, GUI, версионирование)
.github/            workflows ci.yml и release.yml, шаблоны issue и pull request
screenshots/        скриншоты для документации
CHANGELOG.md        история изменений (Keep a Changelog)
CONTRIBUTING.md     как участвовать в разработке и выпускать релизы
Makefile            make run / test / compile / appimage / release / clean
pyproject.toml      метаданные пакета: динамическая версия, ссылки, extras dev
requirements.txt    runtime-зависимости; requirements-dev.txt — + pytest и pyinstaller
run.sh              запуск из исходников
dist/               локальная сборка AppImage (в git не входит; бинарники — в GitHub Releases)
```

## Решение проблем

- **«Docker недоступен» / permission denied на `/var/run/docker.sock`.** Демон не запущен или пользователь не в
  группе `docker`: `sudo systemctl enable --now docker && sudo usermod -aG docker "$USER"`, затем перезайдите в
  сеанс.
- **Порт занят.** Укажите другой порт в настройках (1024–65535) или остановите другой OVMS. Если на порту отвечает
  чужой OVMS, приложение сообщит об этом и не тронет чужой контейнер: управляется только контейнер с меткой
  `vinodeck.managed=true`.
- **Модель долго грузится при первом старте.** Первый запуск модели может занимать минуты (чтение весов, компиляция
  для GPU/NPU). Прогресс виден в консоли, время ожидания задаётся `VINODECK_START_TIMEOUT`.
- **Модель не запускается на GPU/NPU.** Проверьте наличие `/dev/dri` или `/dev/accel` и драйверов Intel; выберите
  «Только CPU» в строке модели — CPU-режим работает на образе `latest-gpu` без дополнительных устройств.
- **Каталог не загружается.** Hugging Face ограничивает частоту запросов с одного IP; приложение покажет
  предупреждение и использует кэш (если он есть). Кнопка «Обновить» повторит запрос позже.
- **AppImage не стартует: `dlopen(): error loading libfuse.so.2`.** Установите `fuse2` или запустите с
  `--appimage-extract-and-run`.
- **Нет русского языка в интерфейсе.** Настройки → Язык → «Русский» (или «Системный» при русской локали).
  «Системный» использует русский, если локаль начинается с `ru`, и английский во всех остальных случаях.
- **Сброс настроек.** Закройте приложение и удалите `~/.config/vinodeck/state.json` (модели и Docker-образы не
  затрагиваются).
- **Где взять готовый AppImage.** В разделе [Releases](https://github.com/Black-Core-Sec/vinodeck/releases/latest)
  (файл `VinoDeck-<версия>-x86_64.AppImage` и `.sha256`); сборка публикуется автоматически при пуше тега `v*`.

## Лицензии

- Код VinoDeck распространяется по лицензии **MIT** (см. `LICENSE`).
- Шрифты **Inter** и **JetBrains Mono** включены на условиях **SIL Open Font License 1.1**
  (`assets/fonts/OFL-Inter.txt`, `assets/fonts/OFL-JetBrainsMono.txt`).
- **PySide6 / Qt** — LGPLv3; **requests** — Apache 2.0; **Python** — PSF License.
- OpenVINO, OpenVINO Model Server и Docker — товарные знаки и проекты их соответствующих владельцев.

---

Репозиторий: <https://github.com/Black-Core-Sec/vinodeck> · Релизы: <https://github.com/Black-Core-Sec/vinodeck/releases>
