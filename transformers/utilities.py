"""Small helpers shared by PyTorch experiments."""

from huggingface_hub import constants
import json
from pathlib import Path
import torch


CACHE_DIR = Path(constants.HF_HUB_CACHE)


def cached_file(modelname, filename):
    """Resolve a file from this repo's Hugging Face cache without network access."""
    modeldir = CACHE_DIR / modelname
    revision = (modeldir / "refs" / "main").read_text(encoding="utf-8").strip()
    tree_file = modeldir / "trees" / f"{revision}.json"
    tree = json.loads(tree_file.read_text(encoding="utf-8"))
    try:
        entry = tree["files"][filename]
    except KeyError as exc:
        raise FileNotFoundError(f"{filename} is not listed in the cached {modelname} revision") from exc

    # LFS files are stored by their content hash; small Git files use blob_id.
    candidates = [entry.get("lfs_sha256"), entry.get("blob_id")]
    for content_id in candidates:
        if content_id:
            path = modeldir / "blobs" / content_id
            if path.is_file():
                return path
    raise FileNotFoundError(
        f"{filename} is listed in the cached {modelname} revision, but its blob is missing "
        f"from {modeldir / 'blobs'}"
    )


def get_device() -> str:
    """Return the best available device name: cuda, mps, or cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
