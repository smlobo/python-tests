# transformers

Small pretrained language models run two ways:

- `*-transformers.py` — with the Hugging Face `transformers` library.
- `*-pytorch.py` — Attention and MLP written in plain PyTorch, loading the pretrained weights from the Hugging Face cache (tokenization via `tokenizers`).

Models: [GPT-2](https://huggingface.co/openai-community/gpt2), [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), [Falcon3-1B-Base](https://huggingface.co/tiiuae/Falcon3-1B-Base).

`utilities.py` holds shared helpers; `*_pytorch.out` are sample outputs.

Run a `-transformers.py` script first to download the model; the `-pytorch.py` scripts read only from the local cache.
