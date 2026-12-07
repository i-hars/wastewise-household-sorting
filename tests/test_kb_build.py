from types import SimpleNamespace
import json

import pytest

import kb.build_kb as kb_builder
from rag.retriever import load_records


def test_kb_build_is_idempotent_and_refuses_to_overwrite_changed_runtime_data(
    tmp_path, monkeypatch
):
    records = [load_records()[0]]
    monkeypatch.setattr(kb_builder, "load_seed_records", lambda: records)
    monkeypatch.setattr(
        kb_builder,
        "get_settings",
        lambda: SimpleNamespace(ww_data=tmp_path),
    )

    assert kb_builder.build() == 1
    assert kb_builder.build() == 1
    (tmp_path / "knowledge.json").write_text("user changes\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        kb_builder.build()
    assert kb_builder.build(replace_existing=True) == 1
    assert json.loads((tmp_path / "knowledge.json").read_text(encoding="utf-8"))[0]["doc_id"] == (
        records[0].doc_id
    )
