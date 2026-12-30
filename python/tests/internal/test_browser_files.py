from pathlib import Path

from transformer_smasher.internal.browser_files import (
    BROWSER_FILES,
    CHAT_TEMPLATE_FILE,
    copy_browser_files,
)


def _write_browser_files(folder: Path, *, jinja: bool) -> None:
    folder.mkdir()
    for name in BROWSER_FILES:
        (folder / name).write_text(name, encoding="utf-8")
    if jinja:
        (folder / CHAT_TEMPLATE_FILE).write_text("template", encoding="utf-8")


def test_copy_browser_files_copies_required_files(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _write_browser_files(src, jinja=False)

    copy_browser_files(src, dst)

    for name in BROWSER_FILES:
        assert (dst / name).read_text(encoding="utf-8") == name
    assert not (dst / CHAT_TEMPLATE_FILE).exists()


def test_copy_browser_files_copies_chat_template_when_present(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _write_browser_files(src, jinja=True)

    copy_browser_files(src, dst)

    assert (dst / CHAT_TEMPLATE_FILE).read_text(encoding="utf-8") == "template"
