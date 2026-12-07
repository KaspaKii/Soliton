#!/usr/bin/env python3
"""
Seeds `fuzz/corpus/<target>/` from `vectors/epmt_vectors.json` so libFuzzer begins
with valid Spec v2.4 encodings across all 7 targets (decode_entry, verify_proof,
verify_batch_proof, verify_delta_proof, hash_block_diff, page_and_undo, snapshot_messages).
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
VECS = json.loads((ROOT / "vectors/epmt_vectors.json").read_text(encoding="utf-8"))
CORPUS = ROOT / "fuzz/corpus"


def write_seed(target: str, name: str, data: bytes) -> None:
    d = CORPUS / target
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)


def main() -> None:
    ew = int(VECS["epoch_width"])
    hdr = bytes.fromhex(VECS["proof_header_commitment"])
    bs = int(VECS["proof_header_blue_score"])
    ehdr = bytes.fromhex(VECS["empty_commitment"])

    write_seed("decode_entry", "inline_88b.bin", bytes.fromhex(VECS["member_inline_entry"]))
    write_seed("decode_entry", "hashed_89b.bin", bytes.fromhex(VECS["member_hashed_entry"]))
    for idx, (_, e_hex) in enumerate(VECS["genesis_utxos"][:4]):
        write_seed("decode_entry", f"gen_{idx}.bin", bytes.fromhex(e_hex))

    for name, h, b, kf, pf in [
        ("member_inline", hdr, bs, "member_inline_key", "member_inline_proof"),
        ("member_hashed", hdr, bs, "member_hashed_key", "member_hashed_proof"),
        ("absent_inline", hdr, bs, "absent_inline_key", "absent_inline_proof"),
        ("absent_hashed", hdr, bs, "absent_hashed_key", "absent_hashed_proof"),
        ("empty", ehdr, 0, "absent_inline_key", "empty_proof"),
    ]:
        payload = h + struct.pack("<QQ", b, ew) + bytes.fromhex(VECS[kf]) + bytes.fromhex(VECS[pf])
        write_seed("verify_proof", f"{name}.bin", payload)

    bkeys = [bytes.fromhex(k) for k in VECS["batch_keys"]]
    write_seed(
        "verify_batch_proof",
        "batch_8.bin",
        hdr + struct.pack("<QQB", bs, ew, len(bkeys)) + b"".join(bkeys) + bytes.fromhex(VECS["batch_proof"]),
    )
    ekeys = [bytes.fromhex(VECS["absent_inline_key"]), bytes.fromhex(VECS["absent_hashed_key"])]
    write_seed(
        "verify_batch_proof",
        "batch_empty.bin",
        ehdr + struct.pack("<QQB", 0, ew, len(ekeys)) + b"".join(ekeys) + bytes.fromhex(VECS["empty_batch_proof"]),
    )

    for name in ("delta_curr_rem", "delta_curr_add", "delta_prev_rem", "delta_prev_add"):
        payload = (
            hdr
            + struct.pack("<QQ", bs, ew)
            + bytes.fromhex(VECS[f"{name}_key"])
            + bytes.fromhex(VECS[f"{name}_proof"])
        )
        write_seed("verify_delta_proof", f"{name}.bin", payload)

    for idx, blk in enumerate(VECS["blocks"][:4]):
        payload = (
            bytes.fromhex(blk["expected_utxo_commitment"])
            + struct.pack("<QQ", int(blk["blue_score"]), ew)
            + bytes.fromhex(blk["expected_epoch_opening"])
        )
        write_seed("snapshot_messages", f"opening_{idx}.bin", payload)

    blk0 = VECS["blocks"][0]
    rems = [bytes.fromhex(k) for k in blk0["removals"][:4]]
    adds = [(bytes.fromhex(k), bytes.fromhex(e)) for k, e in blk0["additions"][:4]]
    buf = bytearray([len(rems), len(adds)])
    for k in rems:
        buf.extend(k)
    for k, e in adds:
        buf.extend(k)
        buf.extend(struct.pack("<H", len(e)))
        buf.extend(e)
    write_seed("hash_block_diff", "blk0.bin", bytes(buf))

    sys.path.insert(0, str(ROOT / "python"))
    import epmt  # noqa: E402

    gen_map = {bytes.fromhex(k): bytes.fromhex(e) for k, e in VECS["genesis_utxos"]}
    tree = epmt.build_pmt_from_dict(gen_map)
    assert tree is not None
    write_seed("page_and_undo", "gen_page_v3.bin", epmt.serialize_incremental_page(tree))

    print(f"Seeded fuzz corpora for all 7 targets under {CORPUS}")


if __name__ == "__main__":
    main()
