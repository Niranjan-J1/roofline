"""Build test fixtures: public config.json plus a reference parameter count.

The reference is worked out from weight-file headers, independently of roofline's
formulas. Every adjustment is recorded in the fixture. Check the tensor names of a
new family by eye: these rules only cover the files seen so far.

usage: python scripts/make_fixtures.py HEADERS.json OUT_DIR REPO [REPO...]
"""

import json
import math
import sys
from pathlib import Path

from roofline.config import find_config, read_config


def reference_count(tensors: dict, tied: bool) -> tuple[int, list[str]]:
    total, notes = 0, set()
    for name, (dtype, shape) in tensors.items():
        n = math.prod(shape)
        if name.endswith(
            (".masked_bias", ".rotary_emb.inv_freq", ".attn.bias")
        ) or (name.endswith(".attention.bias") and dtype == "U8"):
            notes.add("excluded stored masks and rotary buffers (not parameters)")
            continue
        if name.endswith("_scales") and dtype == "U8":
            notes.add("excluded quantization scales")
            continue
        if name.endswith("_blocks") and dtype == "U8":
            notes.add("packed 4-bit blocks hold two weights per byte")
            n *= 2
        if name == "lm_head.weight" and tied:
            notes.add("excluded the stored copy of the tied output weights")
            continue
        total += n
    return total, sorted(notes)


def main(headers_path: str, out_dir: str, repos: list[str]) -> None:
    headers = json.loads(Path(headers_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for repo in repos:
        config = read_config(find_config(repo)[0])
        tied = config.get("tie_word_embeddings", config.get("model_type") == "gpt2")
        total, notes = reference_count(headers[repo], tied)
        data = {
            "repo": repo,
            "notice": (
                f"'config' is copied from https://huggingface.co/{repo} and reformatted "
                "(changed by roofline: wrapped with a reference count). It is not "
                "covered by roofline's MIT license; see THIRD_PARTY_NOTICES.md."
            ),
            "reference_params": total,
            "reference_source": "weight-file headers (tensor names and shapes)",
            "adjustments": notes,
            "config": config,
        }
        slug = repo.split("/")[-1].lower().replace(".", "_")
        text = json.dumps(data, indent=2) + "\n"
        (out / f"{slug}.json").write_text(text, encoding="utf-8")
        print(f"{repo}: {total:,} {notes}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
