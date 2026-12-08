from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentic_piping import attachments
from agentic_piping.case_data import CaseAttachment, load_case


def test_table_psd_interpolates_log_linear(tmp_path: Path) -> None:
    table = tmp_path / "psd.csv"
    table.write_text("size_mm,passing\n0.01,2\n0.063,4\n0.1,10\n0.15,70\n0.2,85\n0.3,100\n", encoding="utf-8")
    result = attachments.psd_from_table(table)
    assert result.values["d70"] == pytest.approx(0.15)
    assert result.values["fines_percent"] == pytest.approx(4.0)
    assert result.values["cu"] == pytest.approx(result.values["d60"] / result.values["d10"])
    assert result.warnings == []


def test_table_psd_reads_micrometres(tmp_path: Path) -> None:
    table = tmp_path / "psd.csv"
    table.write_text("size (µm);passing\n63;4\n100;10\n150;70\n300;100\n", encoding="utf-8")
    assert attachments.psd_from_table(table).values["d70"] == pytest.approx(0.15)


def test_parse_reply_flags_inconsistent_values() -> None:
    reply = '```json\n{"d10": 0.2, "d50": 0.1, "d60": 0.3, "d70": null, "fines_percent": 120, "curve": [], "confidence": "low"}\n```'
    result = attachments.parse_psd_reply(reply)
    assert result.values["d70"] is None
    assert any("increasing" in w for w in result.warnings)
    assert any("Fines" in w for w in result.warnings)
    rows = attachments.case_rows(result, "S1", "psd.png")
    assert {r["field"] for r in rows} == {"soil.d10", "soil.d50", "soil.d60", "soil.fines_content"}
    assert all(r["source"] == "figure:psd.png" for r in rows)


def test_view_attachment_sends_image_to_model(tmp_path: Path) -> None:
    image = tmp_path / "psd.png"
    image.write_bytes(b"\x89PNG fake")
    model = FakeListChatModel(responses=["Gap-graded below 0.1 mm."])
    attachment = CaseAttachment("A1", "S1", "psd.png", "image", str(image))
    assert attachments.view_attachment(model, attachment, "Is it gap graded?") == "Gap-graded below 0.1 mm."


def test_load_case_with_attachments(tmp_path: Path) -> None:
    (tmp_path / "psd.png").write_bytes(b"x")
    case_file = tmp_path / "case.json"
    case_file.write_text(
        json.dumps(
            {
                "case_id": "c",
                "sections": [{"section_id": "S1", "inputs": {}}],
                "attachments": [{"section_id": "S1", "path": "psd.png"}],
            }
        ),
        encoding="utf-8",
    )
    case = load_case(case_file)
    assert case.attachments[0].attachment_id == "A1"
    assert Path(case.attachments[0].path) == tmp_path / "psd.png"
