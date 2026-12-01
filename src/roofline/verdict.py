"""One-GPU fit verdicts for each memory scenario.

A verdict compares an estimate with one GPU's memory. It does not suggest how to
split a model across GPUs, and system RAM plays no part.
"""

from __future__ import annotations

from dataclasses import dataclass

from roofline.config import CHECKED_FAMILIES, ModelConfig
from roofline.env import Hardware
from roofline.memory import GB, Scenario

# Estimates leave out framework overhead, so keep headroom. Not tested on hardware.
TIGHT_ABOVE = 0.80

NO, TIGHT, LIKELY = "no", "tight", "likely"


@dataclass(frozen=True)
class Verdict:
    label: str
    status: str  # NO, TIGHT or LIKELY
    reason: str


@dataclass(frozen=True)
class Fit:
    verdicts: tuple[Verdict, ...]  # empty if no verdict can be given
    vram_bytes: int | None
    notes: tuple[str, ...]


def _no_verdict(reason: str) -> Fit:
    return Fit((), None, (f"No verdict: {reason}",))


def judge(
    raw: dict,
    c: ModelConfig,
    scenarios: tuple[Scenario, ...] | None,
    hardware: Hardware,
) -> Fit:
    """`scenarios` is None when the model's parameters cannot be counted."""
    nested = raw.get("text_config")
    configs = [raw, nested] if isinstance(nested, dict) else [raw]

    def has(*keys: str) -> bool:
        return any(cfg.get(key) for cfg in configs for key in keys)

    if scenarios is None:
        return _no_verdict("roofline cannot count this model's parameters.")
    if has("quantization_config"):
        return _no_verdict(
            "the model is already quantized, and these estimates do not describe "
            "its weights."
        )
    if c.family not in CHECKED_FAMILIES:
        return _no_verdict(
            "this model type has not been checked against real weights, so roofline "
            "does not rate its fit."
        )
    if hardware.gpu_count is None:
        return _no_verdict("the GPU count is unknown. Try --gpus 1 --vram GB.")
    if hardware.gpu_count == 0:
        return _no_verdict("no GPU. To check one, add --gpus 1 --vram GB.")
    vram = hardware.vram_bytes
    if vram is None:
        return _no_verdict("GPU memory is unknown. Add --vram GB.")

    # Some layouts have parts the formulas skip, so a fit cannot look comfortable.
    undercounted = has("vision_config", "audio_config", "is_encoder_decoder")

    verdicts = []
    for s in scenarios:
        used = s.total / vram
        reason = f"{s.total / GB:,.2f} GB is {100 * used:,.0f}% of {vram / GB:,.2f} GB"
        if s.total > vram:
            status = NO
            reason += f"; largest part: {s.dominant.name}"
        elif used > TIGHT_ABOVE:
            status = TIGHT
            reason += "; little room for overhead"
        elif s.key == "full_training":
            status = TIGHT
            reason += "; training is never rated above tight"
        elif undercounted:
            status = TIGHT
            reason += "; some model parts are not counted"
        else:
            status = LIKELY
        verdicts.append(Verdict(s.label, status, reason))

    notes = []
    if hardware.gpu_count > 1:
        notes.append(
            f"Checks ONE GPU only, not all {hardware.gpu_count}. Splitting a model "
            "across GPUs is not assessed."
        )
    notes.append(
        "Estimates, not guarantees: the 80% cutoff for 'tight' is untested."
    )
    return Fit(tuple(verdicts), vram, tuple(notes))
