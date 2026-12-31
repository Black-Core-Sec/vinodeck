PYTHON ?= python3

.PHONY: help run test compile appimage release clean

help:
	@echo "VinoDeck — основные команды:"
	@echo "  make run                   запустить из исходников (./run.sh)"
	@echo "  make test                  прогнать pytest (offscreen)"
	@echo "  make compile               проверить синтаксис Python и shell-скриптов"
	@echo "  make appimage              собрать dist/VinoDeck-<версия>-x86_64.AppImage"
	@echo "  make release VERSION=1.1.0 поднять версию, обновить CHANGELOG, сделать коммит и тег"
	@echo "  make clean                 удалить кэши и артефакты сборки"

run:
	./run.sh

test:
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest tests

compile:
	$(PYTHON) -m compileall -q src tests tools
	bash -n run.sh packaging/build-appimage.sh

appimage:
	bash packaging/build-appimage.sh

release:
	@test -n "$(VERSION)" || (echo "Использование: make release VERSION=x.y.z"; exit 1)
	$(PYTHON) tools/bump_version.py $(VERSION)

clean:
	rm -rf .pytest_cache build dist/*.AppDir dist/*.AppImage dist/*.sha256 squashfs-root
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.py[co]' -delete
