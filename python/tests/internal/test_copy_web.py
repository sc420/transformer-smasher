from pathlib import Path

from transformer_destroyer.internal.copy_web import copy_to_web


def test_copy_to_web_copies_tree(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "onnxruntime-genai").mkdir(parents=True)
    (src / "onnxruntime-genai" / "model.onnx").write_bytes(b"onnx")
    copy_to_web(src, dst)
    assert (dst / "onnxruntime-genai" / "model.onnx").read_bytes() == b"onnx"


def test_copy_to_web_replaces_existing_dest(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "model.onnx").write_bytes(b"new")
    dst.mkdir()
    (dst / "stale.txt").write_text("old", encoding="utf-8")
    copy_to_web(src, dst)
    assert (dst / "model.onnx").read_bytes() == b"new"
    assert not (dst / "stale.txt").exists()
