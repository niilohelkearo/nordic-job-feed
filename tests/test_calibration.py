"""Unit tests for Phase 2.5 calibration & precision evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from calibration.evaluate_calibration import evaluate, passes_telegram_gate, spearman_rho
from calibration.rate_cli import derive_label, export_boundary_examples
from calibration.train_local_adapter import build_chat_examples, build_lora_command, write_mlx_dataset


def test_spearman_rho_perfect_and_inverse():
    assert abs(spearman_rho([10, 20, 30, 40], [1, 2, 3, 4]) - 1.0) < 1e-6
    assert abs(spearman_rho([10, 20, 30, 40], [4, 3, 2, 1]) + 1.0) < 1e-6


def test_evaluate_dual_meter_and_fnr():
    gold = [
        {
            "id": 1,
            "title": "Strategy Trainee",
            "company": "UPM",
            "url": "https://example.fi/1",
            "user_rating": "Dream",
            "user_interest_iem": 95,
            "user_requirements_match": 80,
            "user_score_anchor": 90,
            "user_reason": "Strong strategy fit",
        },
        {
            "id": 2,
            "title": "Office Assistant",
            "company": "Epassi",
            "url": "https://example.fi/2",
            "user_rating": "Strong",
            "user_interest_iem": 60,
            "user_requirements_match": 95,
            "user_score_anchor": 78,
            "user_reason": "Very approachable",
        },
        {
            "id": 3,
            "title": "CAD Intern",
            "company": "Granlund",
            "url": "https://example.fi/3",
            "user_rating": "Skip",
            "user_interest_iem": 20,
            "user_requirements_match": 20,
            "user_score_anchor": 25,
            "user_reason": "Wrong engineering domain",
        },
    ]
    preds = [
        {
            "url": "https://example.fi/1",
            "interest_iem": 90,
            "requirements_match": 82,
            "scores": {"technical": 80, "experience": 84, "behavioral": 88, "career": 92},
            "location_verdict": "PASS",
            "language_verdict": "PASS",
            "schedule_verdict": "PASS",
        },
        {
            "url": "https://example.fi/2",
            "interest_iem": 55,
            "requirements_match": 88,
            "scores": {"technical": 50, "experience": 55, "behavioral": 55, "career": 50},
            "location_verdict": "PASS",
            "language_verdict": "PASS",
            "schedule_verdict": "PASS",
        },
        {
            "url": "https://example.fi/3",
            "interest_iem": 25,
            "requirements_match": 25,
            "scores": {"technical": 25, "experience": 25, "behavioral": 25, "career": 25},
            "location_verdict": "PASS",
            "language_verdict": "PASS",
            "schedule_verdict": "PASS",
        },
    ]
    report = evaluate(gold, preds)
    assert report["evaluated"] == 3
    assert report["dream_strong_fnr"] == 0.0  # #2 passes via requirements_match >= 75!
    assert report["telegram_precision"] == 1.0
    assert report["interest_iem_mae"] == 5.0
    assert report["requirements_match_mae"] == 4.67


def test_passes_telegram_gate_respects_fail_gates():
    assert passes_telegram_gate({"overall": 40, "requirements_match": 80})
    assert not passes_telegram_gate({"overall": 90, "requirements_match": 90, "schedule_verdict": "FAIL"})


def test_derive_label_and_boundary_export():
    assert derive_label(95, 80) == "Dream"
    assert derive_label(40, 80) == "Strong"
    assert derive_label(20, 20) == "Skip"
    md = export_boundary_examples(
        [{"user_rating": "Dream", "user_interest_iem": 95, "user_requirements_match": 80, "company": "UPM", "title": "Strategy", "user_reason": "Great"}]
    )
    assert "| Dream | 95 | 80 | UPM — Strategy | Great |" in md


def test_train_local_adapter_dataset_and_cmd(tmp_path: Path):
    gold = [
        {"title": "Strategy Trainee", "company": "UPM", "location": "Helsinki", "body_clean": "Summer 2027 strategy.", "user_rating": "Dream", "user_interest_iem": 95, "user_requirements_match": 85, "user_score_anchor": 90, "user_reason": "Great"},
        {"title": "CAD Intern", "company": "Firm", "location": "Tampere", "body_clean": "AutoCAD.", "user_rating": "Skip", "user_interest_iem": 20, "user_requirements_match": 20, "user_score_anchor": 25, "user_reason": "Wrong domain"},
    ]
    examples = build_chat_examples(gold, "# Rubric")
    n_train, n_valid = write_mlx_dataset(examples, tmp_path)
    assert n_train >= 1 and n_valid >= 1
    row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    assert len(row["messages"]) == 3
    cmd = build_lora_command("./model", tmp_path, tmp_path / "adapter", iters=50)
    assert "mlx_lm.lora" in cmd and "--iters" in cmd
