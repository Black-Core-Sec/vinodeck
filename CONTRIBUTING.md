# Участие в разработке VinoDeck

Спасибо за интерес к проекту! Ниже — как быстро поднять окружение, что проверять перед PR и как устроены версии и
релизы.

## Окружение

Нужны Linux x86_64, Python 3.10+ (проверено на 3.12–3.14) и Docker (для живых проверок; тесты работают офлайн).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
./run.sh                      # запуск из исходников
QT_QPA_PLATFORM=offscreen python -m pytest tests
```

Для запуска GUI без дисплея (CI, сервер) используется `QT_QPA_PLATFORM=offscreen`. Каждый тест получает временные
каталоги через `VINODECK_CONFIG_DIR`, `VINODECK_CACHE_DIR`, `VINODECK_DATA_DIR`, `VINODECK_MODELS_DIR` (см.
`tests/conftest.py`).

## Структура

- `src/vinodeck/` — приложение: `app.py` (точка входа), `main_window.py` (окно, статус, задачи, консоль), `pages/`
  (пять страниц), бэкенд-модули (`runtime.py`, `deployment.py`, `hf_catalog.py`, `api_client.py`, `models.py`,
  `hardware.py`, `config.py`, `i18n.py`).
- `src/vinodeck/locale/ru.json` — русский каталог строк. Интерфейс двуязычный: все видимые строки оборачиваются в
  `tr("...")`, английский — исходный, русский — в JSON. Тест `tests/test_i18n.py` проверяет, что каждая строка
  переведена и плейсхолдеры `{...}` совпадают.
- `packaging/` — PyInstaller-spec, `AppRun`, `.desktop`, `build-appimage.sh`.
- `tools/bump_version.py` — управление версиями и CHANGELOG.
- `tests/` — pytest-набор (backend, каталог HF, API-клиент, локализация, offscreen-GUI, брендинг и версионирование).
- `.github/workflows/` — `ci.yml` (тесты и проверки) и `release.yml` (сборка AppImage и публикация релиза по тегу).

## Стиль кода

- Python 3.10+, `from __future__ import annotations`, аннотации типов, длина строки до 120 символов.
- Без сторонних зависимостей, кроме `PySide6-Essentials` и `requests`; UI-поток не блокируется — долгие операции
  выполняются через `Task` и `window.run_task(...)`.
- Строки интерфейса — только через `tr(...)`; новые ключи сразу добавляйте в `locale/ru.json`.
- Цвета и шрифты — из `theme.py` (`build_qss(palette)`), виджеты — из `widgets.py`, иконки — из `icons.py`.
- Не копируйте код из других проектов с несовместимой лицензией.

## Коммиты и pull request

- Коммиты в стиле [Conventional Commits](https://www.conventionalcommits.org/ru/v1.0.0/):
  `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`, `chore: ...`, `refactor: ...`.
- Перед PR выполните `make test` и `make compile`; для изменений UI приложите скриншот (тёмная и, если затронуто,
  светлая тема).
- Один PR — одна логическая задача. Описывайте, что и зачем изменено, и как проверяли.

## Версионирование и релизы

Проект следует [Semantic Versioning](https://semver.org/lang/ru/): `MAJOR.MINOR.PATCH`.

- **PATCH** — исправления без изменения поведения и интерфейса.
- **MINOR** — новые возможности, обратно совместимые изменения.
- **MAJOR** — несовместимые изменения (например, формата `state.json` или CLI).

Единственный источник версии — `__version__` в `src/vinodeck/__init__.py`; `pyproject.toml` читает его динамически.
Тест `tests/test_versioning.py` проверяет, что версия — корректный SemVer, а `CHANGELOG.md` содержит раздел для неё.

Порядок выпуска:

1. Опишите изменения в разделе `## [Unreleased]` файла `CHANGELOG.md`.
2. Убедитесь, что `make test` проходит.
3. Поднимите версию (обновит `__init__.py`, перенесёт `Unreleased` в новый раздел, создаст коммит и аннотированный
   тег `vX.Y.Z`):

   ```bash
   python tools/bump_version.py minor          # или patch / major / 1.3.0
   git push --follow-tags origin main
   ```

4. Пуш тега `v*` запускает `.github/workflows/release.yml`: тесты, сборку AppImage в GitHub Actions и публикацию
   GitHub Release с вложенными `VinoDeck-<версия>-x86_64.AppImage` и `.sha256`.

Скрипт `tools/bump_version.py` поддерживает `--dry-run`, `--no-git`, `--push`; `make release VERSION=1.1.0` —
короткий путь.

## Локальная сборка AppImage

```bash
pip install -r requirements-dev.txt
bash packaging/build-appimage.sh     # результат: dist/VinoDeck-<версия>-x86_64.AppImage и .sha256
```

Нужны `curl`, `mksquashfs` (`squashfs-tools`) и сеть при первом запуске (скачивается `appimagetool`).
