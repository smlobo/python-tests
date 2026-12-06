"""Small helpers shared by PyTorch experiments."""

from huggingface_hub import constants
import json
from pathlib import Path
import torch


CACHE_DIR = Path(constants.HF_HUB_CACHE)


def bpe(token, ranks, cache):
    """Apply byte-pair merges to a pre-tokenized string and cache the result."""
    if token in cache:
        return cache[token]

    word = tuple(token)
    while len(word) > 1:
        pairs = set(zip(word, word[1:]))
        pair = min(pairs, key=lambda candidate: ranks.get(candidate, float("inf")))
        if pair not in ranks:
            break

        first, second = pair
        merged = []
        index = 0
        while index < len(word):
            try:
                next_index = word.index(first, index)
                merged.extend(word[index:next_index])
                index = next_index
            except ValueError:
                merged.extend(word[index:])
                break

            if index + 1 < len(word) and word[index:index + 2] == pair:
                merged.append(first + second)
                index += 2
            else:
                merged.append(word[index])
                index += 1
        word = tuple(merged)

    cache[token] = word
    return word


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


def bytes_to_unicode():
    """Return Qwen/GPT-style reversible mapping from bytes to Unicode chars."""
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    chars = visible[:]
    extra = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {byte: chr(char) for byte, char in zip(visible, chars)}


def get_device() -> str:
    """Return the best available device name: cuda, mps, or cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
