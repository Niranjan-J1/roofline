import dataclasses
import io
import json
import sys

import pytest

from roofline import env, report
from roofline.cli import main
from roofline.config import parse_config
from roofline.env import detect_hardware
from roofline.memory import Component, Scenario, memory_scenarios
from roofline.verdict import LIKELY, NO, TIGHT, judge
from test_memory import QWEN_7B as UNLABELLED_7B
from test_params import LLAMA_70B

RAW = {"model_type": "llama"}
# Only checked model types get a verdict.
QWEN_7B = dataclasses.replace(UNLABELLED_7B, family="qwen2")


@pytest.fixture(autouse=True)
def no_real_hardware(monkeypatch):
    monkeypatch.setattr(env, "probe_gpus", lambda: env.Probe("unavailable", "test"))
    monkeypatch.setattr(env, "_detect_ram", lambda: (32_000_000_000, 8_000_000_000))


def hardware(gpus=1, vram=24.0):
    return detect_hardware(gpus, vram, env={})


def scenario(gb, key="inference"):
    return Scenario(key, key, (Component("weights", round(gb * 1e9)),))


def status(gb, key="inference", raw=RAW):
    return judge(raw, QWEN_7B, (scenario(gb, key),), hardware()).verdicts[0].status


@pytest.mark.parametrize(
    "gb, expected",
    [(1, LIKELY), (19.2, LIKELY), (19.21, TIGHT), (24, TIGHT), (24.01, NO)],
)
def test_thresholds(gb, expected):
    assert status(gb) == expected


def test_full_training_is_never_better_than_tight():
    assert status(1, "full_training") == TIGHT
    assert status(25, "full_training") == NO


@pytest.mark.parametrize(
    "extra",
    [
        {"vision_config": {"a": 1}},
        {"is_encoder_decoder": True},
        {"text_config": {"audio_config": {"a": 1}}},
    ],
)
def test_uncounted_parts_cap_the_verdict_at_tight(extra):
    assert status(1, raw={**RAW, **extra}) == TIGHT


def test_qwen_7b_on_24_gb():
    scenarios = memory_scenarios(QWEN_7B, 1, 4096, 16)
    fit = judge(RAW, QWEN_7B, scenarios, hardware())
    assert [v.status for v in fit.verdicts] == [LIKELY, NO, NO]
    shorter = memory_scenarios(QWEN_7B, 1, 1024, 16)
    fit = judge(RAW, QWEN_7B, shorter, hardware())
    assert [v.status for v in fit.verdicts] == [LIKELY, TIGHT, NO]


@pytest.mark.parametrize(
    "raw, scenarios, hw, reason",
    [
        (RAW, None, (1, 24.0), "cannot count"),
        ({"quantization_config": {"bits": 4}}, (scenario(1),), (1, 24.0), "quantized"),
        (RAW, (scenario(1),), (None, None), "no GPU"),
        (RAW, (scenario(1),), (0, 24.0), "no GPU"),
        (RAW, (scenario(1),), (2, None), "memory is unknown"),
    ],
)
def test_no_verdict_cases(raw, scenarios, hw, reason):
    fit = judge(raw, QWEN_7B, scenarios, detect_hardware(*hw, env={}))
    assert fit.verdicts == () and reason in fit.notes[0]


def test_unknown_gpu_count_gives_no_verdict(monkeypatch):
    monkeypatch.setattr(env, "probe_gpus", lambda: env.Probe("failed", "broken"))
    fit = judge(RAW, QWEN_7B, (scenario(1),), detect_hardware(env={}))
    assert fit.verdicts == () and "count is unknown" in fit.notes[0]


def test_several_gpus_are_judged_as_one():
    fit = judge(RAW, QWEN_7B, (scenario(30),), hardware(gpus=8))
    assert fit.verdicts[0].status == NO  # memory is never added together
    assert any("ONE GPU only, not all 8" in n for n in fit.notes)


def test_unchecked_model_type_gets_no_verdict():
    c = parse_config(LLAMA_70B)  # no model_type
    fit = judge(LLAMA_70B, c, (scenario(1),), hardware())
    assert fit.verdicts == () and "not been checked" in fit.notes[0]


def run_cli(tmp_path, *flags):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**LLAMA_70B, "model_type": "llama"}))
    assert main([str(path), *flags]) == 0


@pytest.mark.parametrize("flags", [["--vram", "200", "--gpus", "1"], ["--fit"]])
def test_cli_prints_fit_section(tmp_path, capsys, flags):
    run_cli(tmp_path, *flags)
    out = capsys.readouterr().out
    assert "Fit (one GPU" in out
    assert ("Likely fits" in out) is ("--vram" in flags)


def test_no_fit_section_without_hardware_flags(tmp_path, capsys):
    run_cli(tmp_path, "--memory")
    assert "Fit (one GPU" not in capsys.readouterr().out


@pytest.mark.parametrize("encoding, mark", [("utf-8", "✓"), ("cp1252", "[ok]")])
def test_symbols_fall_back_when_console_cannot_print_them(monkeypatch, encoding, mark):
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    monkeypatch.setattr(sys, "stdout", stream)
    fit = judge(RAW, QWEN_7B, (scenario(1),), hardware())
    text = report.render_fit(fit)
    assert mark in text
    text.encode(encoding)  # must not raise
