"""Stage contracts, lazy-import guarantees, shared-helper parity, and edge-case gates.

All tests run cleanly without torch/transformers/fastapi installed.
"""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from awembed import (  # noqa: E402
    capture,
    cli,
    compare,
    corpus,
    distill,
    evaluate,
    probe,
    quantize,
    serve,
    teacher,
)


@pytest.mark.parametrize("stage", [*cli.STAGES, "serve"])
def test_every_stage_help_works_without_torch(stage: str) -> None:
    """Every advertised stage must answer --help even on a CPU/no-torch machine."""
    r = subprocess.run(
        [sys.executable, "-m", "awembed.cli", stage, "--help"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(PKG),
        timeout=60,
    )
    assert r.returncode == 0, f"{stage} --help failed:\n{r.stderr}"
    assert "usage:" in r.stdout.lower(), r.stdout


def test_shared_student_helpers_stay_byte_identical() -> None:
    """The standalone stage files carry byte-identical copies of shared helpers."""
    shared_three = ("load_student", "pool_last_token", "encode_texts", "tiny_student")
    for fn_name in shared_three:
        d_src = inspect.getsource(getattr(distill, fn_name))
        q_src = inspect.getsource(getattr(quantize, fn_name))
        e_src = inspect.getsource(getattr(evaluate, fn_name))
        assert d_src == q_src == e_src, f"{fn_name} drifted across distill/quantize/evaluate"
    assert distill.QUERY_PREFIX == quantize.QUERY_PREFIX == evaluate.QUERY_PREFIX
    assert inspect.getsource(quantize.load_int8) == inspect.getsource(evaluate.load_int8)


def test_dispatch_restores_full_sys_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ["prog", "--orig", "value"]
    monkeypatch.setattr(sys, "argv", list(original))
    rc = cli.main(["probe", "--self-test"])
    assert rc == 0
    assert sys.argv == original


def test_corpus_honors_min_queries_and_top_level_siblings(tmp_path: Path) -> None:
    readings = [
        {
            "rel": "alpha",
            "reading": "alpha module handles widgets and sprockets",
            "prompt_version": "v1",
        },
        {"rel": "beta", "reading": "beta handles gears and pulleys", "prompt_version": "v1"},
        {"rel": "gamma", "reading": "gamma handles levers and springs", "prompt_version": "v1"},
        {"rel": "delta", "reading": "delta handles axles and bearings", "prompt_version": "v1"},
    ]
    readings_path = tmp_path / "readings.jsonl"
    readings_path.write_text(
        "\n".join(json.dumps(r) for r in readings) + "\n", encoding="utf-8"
    )
    out_path = tmp_path / "corpus.jsonl"

    # Top-level dirs with zero name/content overlap must still find top-level siblings.
    hn = corpus._hard_negatives(
        "quantum flux capacitor",
        "alpha",
        readings[0]["reading"],
        ["alpha", "beta", "gamma", "delta"],
        {r["rel"]: r["reading"] for r in readings},
    )
    assert len(hn) == corpus.HARD_NEG_K
    assert "alpha" not in hn

    # --min-queries gate must refuse when fewer rows exist, and pass when met.
    assert corpus.build(readings_path, out_path, min_queries=100) == 1
    assert not out_path.exists()
    assert corpus.build(readings_path, out_path, min_queries=4) == 0
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 4
    assert all(len(r["hard_negatives"]) == corpus.HARD_NEG_K for r in rows)


def test_compare_rejects_negative_dims_and_query_dim_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]
    queries = [{"query": "q", "gold": "a"}]

    with pytest.raises(ValueError, match="dims"):
        compare.score(docs, queries, [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]], dims=-1)

    with pytest.raises(RuntimeError, match="dims"):
        compare.compare({"m": "u"}, docs, queries, {}, {}, dims=-2)

    calls = {"n": 0}

    def mismatched(url: str, texts: list[str], batch: int = compare._EMBED_BATCH):
        del url, batch
        calls["n"] += 1
        # Docs are 2-d, queries are 3-d -> must refuse loudly.
        dim = 2 if calls["n"] == 1 else 3
        return [[1.0] + [0.0] * (dim - 1) for _ in texts]

    monkeypatch.setattr(compare, "embed", mismatched)
    with pytest.raises(RuntimeError, match="inconsistent vector length"):
        compare.compare({"m": "u"}, docs, queries, {}, {})


def test_capture_records_measured_dim_and_rejects_empty_negatives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_corpus = tmp_path / "bad.jsonl"
    bad_corpus.write_text(
        json.dumps(
            {
                "query": "where is x?",
                "positive_summary": "x lives here",
                "hard_negatives": [],
                "hard_negative_summaries": [],
                "split": "train",
                "kind": "synthetic",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="inline negative summaries"):
        capture.load_corpus(bad_corpus)

    class _SmallTeacher:
        def embed(self, texts: list[str], model: str) -> np.ndarray:
            del model
            vecs = np.ones((len(texts), 16), dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs

    monkeypatch.setattr(
        capture,
        "encode_sharded",
        lambda teacher, texts, model, shard_dir, shard_size: teacher.embed(texts, model),
    )

    good_corpus = tmp_path / "good.jsonl"
    good_corpus.write_text(
        json.dumps(
            {
                "query": "where is x?",
                "positive_dir": "src/x",
                "positive_summary": "x lives here",
                "hard_negatives": ["src/y"],
                "hard_negative_summaries": ["y lives here"],
                "split": "train",
                "kind": "synthetic",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert capture.run(good_corpus, out, seed=1, teacher=_SmallTeacher(), shard=4) == 0
    manifest = json.loads((out / "teacher_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dim"] == 16


def test_serve_resolve_honors_sidecar_and_refuses_missing_onnx(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no ONNX model"):
        serve._resolve(tmp_path)

    (tmp_path / "onnx").mkdir()
    onnx_file = tmp_path / "onnx" / "model_quantized.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    (tmp_path / "onnx_sidecar.json").write_text(
        json.dumps({"pooling": "last"}), encoding="utf-8"
    )
    resolved_path, pooling = serve._resolve(tmp_path)
    assert resolved_path == onnx_file
    assert pooling == "last"


def test_probe_and_teacher_and_moat_modules_import_without_torch() -> None:
    assert probe._self_test() == 0
    assert teacher.MODEL_ID == "nvidia/NV-Embed-v2"
    # Verify no top-level `import torch` exists in stage modules.
    for mod in (distill, quantize, evaluate, teacher, serve):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        top_imports = [
            alias.name
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        top_froms = [
            node.module or ""
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
        ]
        assert not any(n.startswith("torch") for n in top_imports + top_froms), mod.__name__
