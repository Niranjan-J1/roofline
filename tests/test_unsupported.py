"""Designs roofline must refuse, unchecked types, and small-model display.

The configs here are written by hand for the tests; they are not copied from repos.
"""

import json

import pytest

from roofline.cli import main
from roofline.config import ConfigError, parse_config
from roofline.report import _shares
from roofline.verify import verify_count
from test_params import LLAMA_70B
from test_verify import fake_hub, info

BERT = {
    "architectures": ["BertForMaskedLM"],
    "model_type": "bert",
    "num_hidden_layers": 12,
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_attention_heads": 12,
    "vocab_size": 30522,
    "max_position_embeddings": 512,
    "hidden_act": "gelu",
    "pad_token_id": 0,
    "use_cache": True,
}

SMALL_GPT2 = {
    "model_type": "gpt2",
    "n_layer": 12,
    "n_embd": 768,
    "n_head": 12,
    "n_positions": 1024,
    "vocab_size": 50257,
}


def run(tmp_path, capsys, raw, *flags):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    code = main([str(path), *flags])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize(
    "flags", [(), ("--full",), ("--memory", "--full"), ("--gpus", "1", "--vram", "24")]
)
def test_bert_shows_no_figures_verdict_or_cache_advice(tmp_path, capsys, flags):
    code, out, _ = run(tmp_path, capsys, BERT, *flags)
    assert code == 0 and "BERT is an encoder design" in out
    for forbidden in (
        "160.13M",
        "136.69M",
        " GB per",
        "KV cache",
        "use_cache is on",
        "GFLOPs",
        "Likely fits",
        "Memory: --memory",
    ):
        assert forbidden not in out, forbidden


@pytest.mark.parametrize(
    "raw, key",
    [
        ({"model_type": "t5", "d_model": 512}, "num_hidden_layers"),
        (
            {
                "model_type": "mamba",
                "num_hidden_layers": 24,
                "hidden_size": 768,
                "vocab_size": 50280,
            },
            "intermediate_size",
        ),
        (
            {"model_type": "falcon", "num_hidden_layers": 32, "hidden_size": 4544},
            "intermediate_size",
        ),
    ],
)
def test_incomplete_unsupported_configs_say_so_and_name_the_key(
    tmp_path, capsys, raw, key
):
    code, out, err = run(tmp_path, capsys, raw)
    assert code == 1 and out == ""
    assert f"model type '{raw['model_type']}' is not supported" in err
    assert key in err


def test_other_missing_key_errors_are_unchanged():
    with pytest.raises(ConfigError) as e:
        parse_config({"model_type": "llama", "num_hidden_layers": 2})
    assert "not supported" not in str(e.value) and "hidden_size" in str(e.value)


@pytest.mark.parametrize("flags", [(), ("--full",), ("--memory",)])
def test_unchecked_type_is_labelled_beside_the_count(tmp_path, capsys, flags):
    _, out, _ = run(tmp_path, capsys, {**LLAMA_70B, "model_type": "newthing"}, *flags)
    assert "NOT CHECKED" in out


def test_checked_type_is_not_labelled(tmp_path, capsys):
    _, out, _ = run(
        tmp_path, capsys, {**LLAMA_70B, "model_type": "llama"}, "--memory", "--full"
    )
    assert "NOT CHECKED" not in out


def test_unchecked_type_gets_no_verdict(tmp_path, capsys):
    raw = {**LLAMA_70B, "model_type": "newthing"}
    _, out, _ = run(tmp_path, capsys, raw, "--gpus", "1", "--vram", "9999")
    assert "No verdict" in out and "Likely fits" not in out


def test_small_model_sizes_are_readable_and_small_cache_is_hidden(tmp_path, capsys):
    _, out, _ = run(tmp_path, capsys, SMALL_GPT2)
    assert "bf16 249 MB | int8 124 MB | 4-bit 62 MB" in out
    assert "KV cache" not in out
    assert "FFW 45%, attention 23%, vocab 31%, positions 1%" in out
    _, full, _ = run(tmp_path, capsys, SMALL_GPT2, "--full")
    assert "38 MB per sequence" in " ".join(full.split()) and "0.00e9" not in full


@pytest.mark.parametrize("digits", [0, 1])
@pytest.mark.parametrize(
    "values", [[56623104, 28311552, 38597376, 786432], [1, 1, 1], [5, 0, 0]]
)
def test_shares_add_up_to_100(values, digits):
    assert sum(float(s) for s in _shares(values, digits)) == pytest.approx(100)


@pytest.mark.parametrize("extra", [308_224, -308_224])
def test_tiny_difference_is_not_shown_as_zero(monkeypatch, extra):
    config = parse_config(LLAMA_70B)
    from roofline.params import count_params

    counts = count_params(config)
    fake_hub(monkeypatch, info(counts.total + extra, BF16=1))
    line = verify_count("org/model", "HF cache", LLAMA_70B, config, counts)[0]
    assert "<0.01%" in line and "0.00%" not in line
