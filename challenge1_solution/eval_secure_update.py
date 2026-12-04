"""
Demonstrates secure_update.py actually rejects a tampered/forged update
rather than just asserting it would -- and measures its real overhead on
top of the compression already verified in compression.py.
"""
import io
import json
import os

import torch

from secure_update import sign_state_dict, verify_state_dict, new_key, TAG_LEN

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(_THIS_DIR, "checkpoints", "gps_regression_server_round_3.pt")


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    key = new_key()
    wrong_key = new_key()

    buf = io.BytesIO()
    torch.save(state_dict, buf)
    raw_bytes = len(buf.getvalue())

    signed = sign_state_dict(state_dict, key)
    print(f"Raw update: {raw_bytes} bytes. Signed update: {len(signed)} bytes "
          f"({TAG_LEN} bytes of HMAC tag = {100*TAG_LEN/raw_bytes:.3f}% overhead)")

    # 1. Legitimate verification with the correct key
    ok, recovered = verify_state_dict(signed, key)
    identical = ok and all(torch.equal(recovered[k], state_dict[k]) for k in state_dict)
    print(f"\n[1] Correct key: accepted={ok}, weights identical after round-trip={identical}")

    # 2. Tampered payload: flip a handful of bytes in the middle of the update
    tampered = bytearray(signed)
    for i in range(len(tampered) // 2, len(tampered) // 2 + 8):
        tampered[i] ^= 0xFF
    ok_tampered, _ = verify_state_dict(bytes(tampered), key)
    print(f"[2] Tampered payload, correct key: accepted={ok_tampered} (must be False)")

    # 3. Forged update signed with the wrong key (attacker without the shared secret)
    forged = sign_state_dict(state_dict, wrong_key)
    ok_forged, _ = verify_state_dict(forged, key)
    print(f"[3] Correctly-formed update, WRONG key: accepted={ok_forged} (must be False)")

    assert ok and identical and not ok_tampered and not ok_forged, "secure_update.py failed its own test"
    print("\nAll three checks behaved as required.")

    out = {
        "raw_bytes": raw_bytes,
        "signed_bytes": len(signed),
        "tag_bytes": TAG_LEN,
        "overhead_fraction": TAG_LEN / raw_bytes,
        "legitimate_update_accepted": ok,
        "weights_identical_after_roundtrip": identical,
        "tampered_update_rejected": not ok_tampered,
        "forged_update_rejected": not ok_forged,
    }
    with open(os.path.join(_THIS_DIR, "secure_update_eval_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {os.path.join(_THIS_DIR, 'secure_update_eval_results.json')}")


if __name__ == "__main__":
    main()
