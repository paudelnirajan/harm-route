"""Sentence embeddings with plain transformers (masked mean pooling, L2-normalized).

Used for near-duplicate detection in the eval set and, later, for the LaBSE comprehension check.
Model-agnostic: any HF encoder id works.
"""

import torch
from transformers import AutoModel, AutoTokenizer


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def embed(texts: list[str], model_id: str, batch_size: int = 64, max_length: int = 256,
          device: str | None = None) -> torch.Tensor:
    """Return unit-length embeddings, shape [n_texts, d_model], float32 on CPU."""
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
        h = model(**batch).last_hidden_state                 # [b, seq, d_model]
        mask = batch["attention_mask"].unsqueeze(-1).to(h.dtype)  # [b, seq, 1], 0 on padding
        summed = (h * mask).sum(dim=1)                       # [b, d_model], padding contributes 0
        counts = mask.sum(dim=1).clamp(min=1)                # [b, 1], real tokens per row
        mean = summed / counts                               # [b, d_model]
        out.append(torch.nn.functional.normalize(mean, dim=-1).float().cpu())
    return torch.cat(out)                                    # [n_texts, d_model]
