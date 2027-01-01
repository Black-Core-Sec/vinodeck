"""Versioning and release tooling tests: SemVer source of truth, CHANGELOG sync, bump script."""
from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "bump_version.py"
sys.path.insert(0, str(ROOT / "tools"))

import bump_version  # noqa: E402


def _copy_project(tmp_path: Path) -> Path:
    (tmp_path / "src" / "vinodeck").mkdir(parents=True)
    (tmp_path / "src" / "vinodeck" / "__init__.py").write_text(
        (ROOT / "src" / "vinodeck" / "__init__.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


class TestVersionSourceOfTruth:
    def test_semver_literal(self):
        import vinodeck

        assert bump_version.SEMVER_RE.match(vinodeck.__version__)
        assert bump_version.read_version(ROOT / "src" / "vinodeck" / "__init__.py") == vinodeck.__version__

    def test_pyproject_reads_version_dynamically(self):
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = data["project"]
        assert "version" not in project, "версия должна быть только в __init__.py (dynamic)"
        assert "version" in project["dynamic"]
        assert data["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "vinodeck.__version__"
        assert project["name"] == "vinodeck"
        assert project["scripts"]["vinodeck"] == "vinodeck.app:main"
        urls = project["urls"]
        assert urls["Repository"] == "https://github.com/Black-Core-Sec/vinodeck"
        assert "dev" in project["optional-dependencies"]

    def test_changelog_has_section_for_current_version(self):
        import vinodeck

        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        assert "## [Unreleased]" in text
        assert f"## [{vinodeck.__version__}] - " in text
        # the first versioned section is the current one
        headings = [line for line in text.splitlines() if line.startswith("## [")]
        assert headings[0] == "## [Unreleased]"
        assert headings[1].startswith(f"## [{vinodeck.__version__}]")

    def test_tooling_files_exist(self):
        for rel in ("CHANGELOG.md", "CONTRIBUTING.md", "Makefile", "requirements-dev.txt",
                    ".github/workflows/ci.yml", ".github/workflows/release.yml",
                    ".github/ISSUE_TEMPLATE/bug_report.yml", ".github/PULL_REQUEST_TEMPLATE.md",
                    ".gitignore", ".gitattributes", "tools/bump_version.py"):
            assert (ROOT / rel).is_file(), rel
        release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        assert "tags: [\"v*\"]" in release and "gh release create" in release
        assert "packaging/build-appimage.sh" in release
        assert "containers/converter/Dockerfile" in release
        assert "ghcr.io/black-core-sec/vinodeck-converter" in release
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "pytest" in ci and "containers/converter/build.sh" in ci


class TestNextVersion:
    @pytest.mark.parametrize("current,part,expected", [
        ("1.0.0", "patch", "1.0.1"),
        ("1.0.0", "minor", "1.1.0"),
        ("1.0.0", "major", "2.0.0"),
        ("1.2.3", "patch", "1.2.4"),
        ("1.2.3", "minor", "1.3.0"),
        ("1.2.3", "major", "2.0.0"),
        ("1.2.3", "3.0.0", "3.0.0"),
        ("0.9.9", "patch", "0.9.10"),
    ])
    def test_bumps(self, current, part, expected):
        assert bump_version.next_version(current, part) == expected

    @pytest.mark.parametrize("bad", ["1.0", "v1.0.0", "1.0.0.0", "01.0.0", "1.0.0-rc1", "", "next"])
    def test_rejects_invalid_versions(self, bad):
        with pytest.raises(bump_version.BumpError):
            bump_version.next_version("1.0.0", bad)


class TestChangelogUpdate:
    def test_moves_unreleased_into_new_section(self):
        text = "# Changelog\n\n## [Unreleased]\n\n- будущее\n\n## [1.0.0] - 2026-01-01\n\n- старое\n"
        out = bump_version.updated_changelog_text(text, "1.1.0", "2026-02-01")
        assert out.index("## [Unreleased]") < out.index("## [1.1.0] - 2026-02-01") < out.index("## [1.0.0]")
        assert "## [Unreleased]\n\n## [1.1.0] - 2026-02-01\n\n- будущее" in out
        assert "- старое" in out

    def test_creates_section_when_unreleased_missing(self):
        text = "# Changelog\n\n## [1.0.0] - 2026-01-01\n"
        out = bump_version.updated_changelog_text(text, "1.0.1", "2026-02-01")
        assert "## [Unreleased]" in out and "## [1.0.1] - 2026-02-01" in out
        assert out.index("## [Unreleased]") < out.index("## [1.0.1]") < out.index("## [1.0.0]")

    def test_duplicate_section_is_rejected(self):
        text = "# Changelog\n\n## [Unreleased]\n\n## [1.0.0] - 2026-01-01\n"
        with pytest.raises(bump_version.BumpError):
            bump_version.updated_changelog_text(text, "1.0.0", "2026-01-01")


class TestBumpCli:
    def test_end_to_end_files_only(self, tmp_path):
        root = _copy_project(tmp_path)
        before = bump_version.read_version(root / "src" / "vinodeck" / "__init__.py")
        proc = subprocess.run([sys.executable, str(TOOL), "minor", "--root", str(root), "--no-git",
                               "--date", "2027-03-04"], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        expected = bump_version.next_version(before, "minor")
        assert bump_version.read_version(root / "src" / "vinodeck" / "__init__.py") == expected
        changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
        assert f"## [{expected}] - 2027-03-04" in changelog
        assert changelog.index("## [Unreleased]") < changelog.index(f"## [{expected}]")
        # package still exposes the new literal version
        init_text = (root / "src" / "vinodeck" / "__init__.py").read_text(encoding="utf-8")
        assert f'__version__ = "{expected}"' in init_text
        assert 'APP_NAME = "VinoDeck"' in init_text

    def test_dry_run_changes_nothing(self, tmp_path):
        root = _copy_project(tmp_path)
        init_file = root / "src" / "vinodeck" / "__init__.py"
        changelog_file = root / "CHANGELOG.md"
        before = (init_file.read_text(encoding="utf-8"), changelog_file.read_text(encoding="utf-8"))
        proc = subprocess.run([sys.executable, str(TOOL), "patch", "--root", str(root), "--no-git", "--dry-run"],
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        assert "dry-run" in proc.stdout
        assert (init_file.read_text(encoding="utf-8"), changelog_file.read_text(encoding="utf-8")) == before

    def test_invalid_target_fails_cleanly(self, tmp_path):
        root = _copy_project(tmp_path)
        proc = subprocess.run([sys.executable, str(TOOL), "banana", "--root", str(root), "--no-git"],
                              capture_output=True, text=True)
        assert proc.returncode == 2
        assert "Ошибка" in proc.stderr

    def test_git_commit_and_tag(self, tmp_path):
        if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
            pytest.skip("git недоступен")
        root = _copy_project(tmp_path)
        subprocess.run(["git", "-C", str(root), "init", "-b", "main"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-m", "init"], check=True, capture_output=True)
        before = bump_version.read_version(root / "src" / "vinodeck" / "__init__.py")
        proc = subprocess.run([sys.executable, str(TOOL), "patch", "--root", str(root), "--date", "2027-04-05"],
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        expected = bump_version.next_version(before, "patch")
        log = subprocess.run(["git", "-C", str(root), "log", "-1", "--pretty=%s"],
                             capture_output=True, text=True, check=True).stdout.strip()
        assert log == f"chore(release): v{expected}"
        tag = subprocess.run(["git", "-C", str(root), "tag", "--list", f"v{expected}"],
                             capture_output=True, text=True, check=True).stdout.strip()
        assert tag == f"v{expected}"
        # the commit includes both bumped files
        files = subprocess.run(["git", "-C", str(root), "show", "--name-only", "--pretty="],
                               capture_output=True, text=True, check=True).stdout.split()
        assert set(files) == {"src/vinodeck/__init__.py", "CHANGELOG.md"}
        assert json.dumps({"ok": True})


def test_bump_tool_never_breaks_repo_version(tmp_path):
    """The repository's own version was not modified by the tests above."""
    import vinodeck

    assert bump_version.read_version(ROOT / "src" / "vinodeck" / "__init__.py") == vinodeck.__version__
