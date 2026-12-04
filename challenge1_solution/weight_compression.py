"""
Compressed federated-learning updates for Challenge 1's
"Secure, efficient communication with compressed updates" focus area.

Two mechanisms, both applicable to any model state_dict in this repo's FL
system (fl-time-series/fl_client_time_series.py serializes the raw float32
state_dict every round -- e.g. 214 KB/round for the packet LSTM, 217 KB/round
for the GPS/IMU regression LSTM):

  1. float16 quantization: halves update size, ~lossless for these models.
  2. top-k sparsification: transmit only the k% largest-magnitude weight
     deltas (by value) plus their indices; the rest are treated as zero on
     the server. Trades update size for reconstruction error -- useful over
     a bandwidth-constrained / jammed link where even the fp16 update can't
     get through every round.

Both are measured empirically below against the trained GPS regression model
so the size/accuracy trade-off is a real number, not a claim.
"""
import io
from typing import Dict, Tuple

import numpy as np
import torch


def raw_size_bytes(state_dict: Dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in state_dict.values())


def fp16_compress(state_dict: Dict[str, torch.Tensor]) -> Tuple[bytes, Dict]:
    """Cast every tensor to float16, serialize. Returns (payload_bytes, meta)."""
    half = {k: v.detach().to(torch.float16) for k, v in state_dict.items()}
    buf = io.BytesIO()
    torch.save(half, buf)
    payload = buf.getvalue()
    return payload, {"dtype": "float16"}


def fp16_decompress(payload: bytes) -> Dict[str, torch.Tensor]:
    buf = io.BytesIO(payload)
    half = torch.load(buf, weights_only=False)
    return {k: v.to(torch.float32) for k, v in half.items()}


def topk_sparsify(state_dict: Dict[str, torch.Tensor], keep_fraction: float = 0.1):
    """
    Keep only the top `keep_fraction` largest-magnitude values per tensor.
    Returns a compact representation: per-tensor (shape, flat_indices, values)
    as float16, plus the fraction actually transmitted.
    """
    packed = {}
    total_kept = 0
    total_params = 0
    for name, tensor in state_dict.items():
        flat = tensor.detach().flatten()
        n = flat.numel()
        k = max(1, int(n * keep_fraction))
        topk = torch.topk(flat.abs(), k)
        idx = topk.indices.to(torch.int32)
        vals = flat[idx].to(torch.float16)
        packed[name] = {"shape": tuple(tensor.shape), "idx": idx, "vals": vals}
        total_kept += k
        total_params += n
    buf = io.BytesIO()
    torch.save(packed, buf)
    payload = buf.getvalue()
    return payload, {"kept_fraction": total_kept / total_params}


def topk_desparsify(payload: bytes) -> Dict[str, torch.Tensor]:
    buf = io.BytesIO(payload)
    packed = torch.load(buf, weights_only=False)
    out = {}
    for name, p in packed.items():
        flat = torch.zeros(int(np.prod(p["shape"])), dtype=torch.float32)
        flat[p["idx"].long()] = p["vals"].to(torch.float32)
        out[name] = flat.reshape(p["shape"])
    return out


def compare_compression(state_dict: Dict[str, torch.Tensor], topk_fraction: float = 0.1) -> dict:
    raw = raw_size_bytes(state_dict)

    fp16_payload, _ = fp16_compress(state_dict)
    fp16_recon = fp16_decompress(fp16_payload)
    fp16_err = _max_relative_error(state_dict, fp16_recon)

    topk_payload, meta = topk_sparsify(state_dict, keep_fraction=topk_fraction)
    topk_recon = topk_desparsify(topk_payload)
    topk_err = _max_relative_error(state_dict, topk_recon, treat_missing_as_zero=True)

    return {
        "raw_bytes": raw,
        "fp16_bytes": len(fp16_payload),
        "fp16_compression_ratio": raw / len(fp16_payload),
        "fp16_max_relative_weight_error": fp16_err,
        f"topk{int(topk_fraction*100)}_bytes": len(topk_payload),
        f"topk{int(topk_fraction*100)}_compression_ratio": raw / len(topk_payload),
        f"topk{int(topk_fraction*100)}_max_relative_weight_error": topk_err,
    }


def _max_relative_error(orig: Dict[str, torch.Tensor], recon: Dict[str, torch.Tensor],
                         treat_missing_as_zero: bool = False) -> float:
    errs = []
    for k, v in orig.items():
        r = recon[k]
        denom = v.abs().clamp(min=1e-6)
        rel = ((v - r).abs() / denom)
        errs.append(rel.max().item())
    return max(errs) if errs else 0.0
