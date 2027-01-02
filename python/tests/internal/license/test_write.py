from pathlib import Path

import pytest

from transformer_smasher.internal.license.write import (
    LICENSE_NAME,
    NOTICE_NAME,
    NOTICE_TEXT,
    apache_license_text,
    card_license,
    llama32_license_text,
    write_license_files,
)
from transformer_smasher.internal.models import LLAMA_1B, QWEN_3B, SMOLLM2_360M


def test_write_license_files_llama_writes_license_and_notice(tmp_path: Path) -> None:
    dest = tmp_path / "hub"
    dest.mkdir()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    write_license_files(dest, LLAMA_1B, weights_dir)

    assert (dest / LICENSE_NAME).read_text(encoding="utf-8") == llama32_license_text()
    assert (dest / NOTICE_NAME).read_text(encoding="utf-8") == NOTICE_TEXT
    assert not (dest / "LICENSE").exists()


def test_write_license_files_copies_base_license(tmp_path: Path) -> None:
    dest = tmp_path / "hub"
    dest.mkdir()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "LICENSE").write_text("Apache License", encoding="utf-8")

    write_license_files(dest, SMOLLM2_360M, weights_dir)

    assert (dest / "LICENSE").read_text(encoding="utf-8") == "Apache License"
    assert not (dest / NOTICE_NAME).exists()


def test_write_license_files_copies_license_txt(tmp_path: Path) -> None:
    dest = tmp_path / "hub"
    dest.mkdir()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "LICENSE.txt").write_text("Research License", encoding="utf-8")

    write_license_files(dest, QWEN_3B, weights_dir)

    assert (dest / "LICENSE").read_text(encoding="utf-8") == "Research License"


def test_write_license_files_missing_apache_license_uses_bundled_text(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "hub"
    dest.mkdir()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    write_license_files(dest, SMOLLM2_360M, weights_dir)

    assert (dest / "LICENSE").read_text(encoding="utf-8") == apache_license_text()


def test_write_license_files_missing_research_license_raises(tmp_path: Path) -> None:
    dest = tmp_path / "hub"
    dest.mkdir()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="LICENSE"):
        write_license_files(dest, QWEN_3B, weights_dir)


def test_card_license_llama_returns_llama_id() -> None:
    assert card_license(LLAMA_1B) == "license: llama3.2\n"


def test_card_license_apache_returns_apache_id() -> None:
    assert card_license(SMOLLM2_360M) == "license: apache-2.0\n"


def test_card_license_qwen_3b_uses_research_license() -> None:
    block = card_license(QWEN_3B)
    assert "license: other" in block
    assert "license_name: qwen-research" in block
    assert "Qwen/Qwen2.5-3B-Instruct" in block


def test_llama32_license_text_contains_notice_sentence() -> None:
    text = llama32_license_text()
    assert "LLAMA 3.2 COMMUNITY LICENSE AGREEMENT" in text
    assert "Notice" in text


def test_apache_license_text_contains_apache_header() -> None:
    text = apache_license_text()
    assert "Apache License" in text
    assert "Version 2.0, January 2004" in text
