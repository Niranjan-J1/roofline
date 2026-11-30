"""Read tensor names, types and shapes from weight-file headers on HuggingFace.

No weight values are downloaded. Works for public safetensors repos.

usage: python scripts/read_headers.py OUT.json REPO [REPO...]
"""

import json
import sys

from huggingface_hub import HfApi


def main(out: str, repos: list[str]) -> None:
    api = HfApi(token=False)  # anonymous: public repos only
    headers = {}
    for repo in repos:
        metadata = api.get_safetensors_metadata(repo)
        headers[repo] = {
            name: (tensor.dtype, list(tensor.shape))
            for file in metadata.files_metadata.values()
            for name, tensor in file.tensors.items()
        }
        print(f"{repo}: {len(headers[repo])} tensors")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(headers, f)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
