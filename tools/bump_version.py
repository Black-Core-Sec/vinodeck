#!/usr/bin/env python3
"""Поднять версию VinoDeck, обновить CHANGELOG и (по желанию) закоммитить, поставить тег и запушить.

Примеры:
    python tools/bump_version.py patch          # 1.0.0 -> 1.0.1
    python tools/bump_version.py minor          # 1.0.0 -> 1.1.0
    python tools/bump_version.py major          # 1.0.0 -> 2.0.0
    python tools/bump_version.py 1.2.0          # явная версия
    python tools/bump_version.py patch --push   # + git push (тег vX.Y.Z запускает релиз в GitHub Actions)

Опции:
    --root PATH      корень репозитория (по умолчанию — родитель каталога tools/)
    --date YYYY-MM-DD дата в CHANGELOG (по умолчанию — сегодня)
    --no-git         только изменить файлы, не трогать git
    --push           после коммита и тега выполнить git push origin main --follow-tags
    --dry-run        показать, что будет сделано, ничего не записывая
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
VERSION_RE = re.compile(r'^(__version__\s*=\s*")([^"]+)(")', re.MULTILINE)
UNRELEASED_RE = re.compile(r"^## \[Unreleased\][ \t]*$", re.MULTILINE)

INIT_REL = Path("src/vinodeck/__init__.py")
CHANGELOG_REL = Path("CHANGELOG.md")
CHANGELOG_HEADER = """# Changelog

Все заметные изменения VinoDeck документируются в этом файле.

## [Unreleased]
"""


class BumpError(RuntimeError):
    """Ошибка входных данных или структуры файлов."""


def parse(version: str) -> tuple[int, int, int]:
    match = SEMVER_RE.match((version or "").strip())
    if not match:
        raise BumpError(f"Некорректная версия {version!r}: ожидается MAJOR.MINOR.PATCH, например 1.2.0")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def next_version(current: str, part: str) -> str:
    major, minor, patch = parse(current)
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    parse(part)  # явная версия — проверяем формат
    return part.strip()


def read_version(init_path: Path) -> str:
    try:
        text = init_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BumpError(f"Не удалось прочитать {init_path}: {exc}") from exc
    match = VERSION_RE.search(text)
    if not match:
        raise BumpError(f"В {init_path} не найдена строка __version__ = \"...\"")
    return match.group(2)


def updated_init_text(text: str, new_version: str) -> tuple[str, str]:
    match = VERSION_RE.search(text)
    if not match:
        raise BumpError('Не найдена строка __version__ = "..."')
    old = match.group(2)
    return old, VERSION_RE.sub(lambda m: m.group(1) + new_version + m.group(3), text, count=1)


def updated_changelog_text(text: str, new_version: str, date: str) -> str:
    if re.search(rf"^## \[{re.escape(new_version)}\]", text, re.MULTILINE):
        raise BumpError(f"В CHANGELOG уже есть раздел для версии {new_version}")
    if not UNRELEASED_RE.search(text):
        # Нет секции Unreleased — добавляем её и новый раздел после вводного заголовка.
        lines = text.splitlines()
        insert_at = 1 if lines and lines[0].startswith("# ") else 0
        block = ["", "## [Unreleased]", "", f"## [{new_version}] - {date}", ""]
        lines[insert_at:insert_at] = block
        return "\n".join(lines).rstrip("\n") + "\n"
    replacement = f"## [Unreleased]\n\n## [{new_version}] - {date}"
    return UNRELEASED_RE.sub(lambda _m: replacement, text, count=1)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True)


def bump(root: Path, target: str, *, date: str, dry_run: bool = False, update_git: bool = True,
         push: bool = False) -> str:
    root = Path(root).resolve()
    init_path = root / INIT_REL
    changelog_path = root / CHANGELOG_REL
    current = read_version(init_path)
    new_version = next_version(current, target)
    if new_version == current:
        raise BumpError(f"Версия уже равна {current}")
    init_old, init_text = updated_init_text(init_path.read_text(encoding="utf-8"), new_version)
    assert init_old == current
    changelog_old = changelog_path.read_text(encoding="utf-8") if changelog_path.exists() else CHANGELOG_HEADER
    changelog_new = updated_changelog_text(changelog_old, new_version, date)

    if dry_run:
        print(f"[dry-run] {current} -> {new_version}")
        return new_version
    init_path.write_text(init_text, encoding="utf-8")
    changelog_path.write_text(changelog_new, encoding="utf-8")
    print(f"Версия: {current} -> {new_version} ({INIT_REL}, {CHANGELOG_REL})")
    if update_git:
        _git(root, "add", str(INIT_REL), str(CHANGELOG_REL))
        _git(root, "commit", "-m", f"chore(release): v{new_version}")
        _git(root, "tag", "-a", f"v{new_version}", "-m", f"VinoDeck {new_version}")
        print(f"Созданы коммит и тег v{new_version}")
        if push:
            _git(root, "push", "--follow-tags", "origin", "main")
            print("Изменения и тег отправлены в origin/main")
    print("Дальше:")
    print(f"  git push --follow-tags origin main   # тег v{new_version} запустит сборку релиза в GitHub Actions")
    return new_version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Поднять версию VinoDeck и обновить CHANGELOG.")
    parser.add_argument("target", help="major | minor | patch | X.Y.Z")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="корень репозитория")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="дата в CHANGELOG (YYYY-MM-DD)")
    parser.add_argument("--no-git", action="store_true", help="не создавать коммит и тег")
    parser.add_argument("--push", action="store_true", help="выполнить git push origin main --follow-tags")
    parser.add_argument("--dry-run", action="store_true", help="ничего не записывать")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", args.date):
            raise BumpError("Дата должна быть в формате YYYY-MM-DD")
        bump(Path(args.root), args.target, date=args.date, dry_run=args.dry_run,
             update_git=not args.no_git, push=args.push)
    except BumpError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"Ошибка git: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
