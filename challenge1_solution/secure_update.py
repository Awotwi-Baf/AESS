"""
Closes the "secure" half of Challenge 1's "secure, efficient communication
with compressed updates" focus area. compression.py already covers
efficient (fp16 / top-k, verified to preserve detections); nothing in the
original solution addressed secure -- an attacker on the same network who
can inject or tamper with a federated update had no obstacle at all.

This is deliberately NOT a full TLS/PKI implementation -- that's disproportionate
weight for a resource-constrained onboard endpoint and out of scope for what
Challenge 1 asks for. What it adds is the piece that directly stops the
threat most relevant to FL specifically: a forged or tampered model update
being accepted into aggregation. HMAC-SHA256 is the standard lightweight
choice for this -- symmetric, a few dozen bytes of overhead, negligible
compute next to the models it protects (55,724-parameter LSTM, 217 KB).

Threat model: integrity + authenticity of the update in transit (did it
come from a client holding the shared key, unmodified). NOT confidentiality
-- the update's content isn't secret here (aggregate statistics, not raw
flight data), and adding encryption on top would be a straightforward
extension (AES-GCM with the same key) but is not this module's job to prove.
Key distribution/rotation is out of scope too, same as it is for every
other FL secure-aggregation scheme built on a pre-shared key.
"""
import hashlib
import hmac
import io
import os
from typing import Dict, Tuple

import torch

TAG_LEN = 32  # HMAC-SHA256 digest size


def sign_payload(payload: bytes, key: bytes) -> bytes:
    tag = hmac.new(key, payload, hashlib.sha256).digest()
    return tag + payload  # tag first, fixed-length prefix


def verify_and_strip(signed_payload: bytes, key: bytes) -> Tuple[bool, bytes]:
    if len(signed_payload) < TAG_LEN:
        return False, b""
    tag, payload = signed_payload[:TAG_LEN], signed_payload[TAG_LEN:]
    expected = hmac.new(key, payload, hashlib.sha256).digest()
    ok = hmac.compare_digest(tag, expected)  # constant-time, avoids timing side-channel
    return ok, payload if ok else b""


def sign_state_dict(state_dict: Dict[str, torch.Tensor], key: bytes) -> bytes:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return sign_payload(buf.getvalue(), key)


def verify_state_dict(signed_payload: bytes, key: bytes):
    ok, payload = verify_and_strip(signed_payload, key)
    if not ok:
        return False, None
    buf = io.BytesIO(payload)
    return True, torch.load(buf, weights_only=False)


def new_key() -> bytes:
    """A fresh 256-bit pre-shared key, for demo/test purposes."""
    return os.urandom(32)
