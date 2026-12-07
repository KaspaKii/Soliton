#!/usr/bin/env python3
"""
Seeds `fuzz/corpus/<target>/` from `vectors/epmt_vectors.json` so libFuzzer begins
with valid Spec v2.4 encodings, and gives the structure-aware targets (verify_batch_proof,
snapshot_sync, epoch_schedule, carried_opening) seeds that reach their deep cases.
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

    # verify_batch_proof, raw mode (first byte even): header, blue score, width, key count (u16),
    # keys taken from the input (u8), sort flag, generator seed, keys, proof.
    def batch_raw(h: bytes, b: int, keys: list, proof: bytes) -> bytes:
        return (
            b"\x00" + h + struct.pack("<QQHBBQ", b, ew, len(keys), len(keys), 1, 0) + b"".join(keys) + proof
        )

    bkeys = [bytes.fromhex(k) for k in VECS["batch_keys"]]
    write_seed("verify_batch_proof", "batch_8.bin", batch_raw(hdr, bs, bkeys, bytes.fromhex(VECS["batch_proof"])))
    write_seed(
        "verify_batch_proof",
        "batch_max_keys.bin",
        b"\x00" + hdr + struct.pack("<QQHBBQ", bs, ew, 4096, len(bkeys), 1, 5) + b"".join(bkeys) + bytes.fromhex(VECS["batch_proof"]),
    )
    ekeys = [bytes.fromhex(VECS["absent_inline_key"]), bytes.fromhex(VECS["absent_hashed_key"])]
    write_seed(
        "verify_batch_proof", "batch_empty.bin", batch_raw(ehdr, 0, ekeys, bytes.fromhex(VECS["empty_batch_proof"]))
    )
    # Honest mode (first byte odd): size shift, UTXO count, query count, layout, member share, seed,
    # block hash, blue score, then (op, position u16, value) proof edits.
    for name, n_utxos, n_query, layout, share, edits in [
        ("honest_small", 40, 12, 0, 128, b""),
        ("honest_chain_288", 289, 300, 2, 128, b""),
        ("honest_max_keys", 2048, 4095, 3, 0, b""),
        ("honest_edited", 64, 32, 1, 128, bytes([0, 10, 0, 0x55, 2, 200, 1, 0])),
    ]:
        payload = b"\x01" + struct.pack("<BHHBBQ", 0, n_utxos, n_query, layout, share, 7) + bytes(32)
        write_seed("verify_batch_proof", f"{name}.bin", payload + struct.pack("<Q", 100) + edits)

    # snapshot_sync: UTXO count, size shift, layout, seed, count cap, byte cap (u16), expand levels,
    # byzantine peers, streaming flag, pin depth, blue score, then (op, index u16, value) edits.
    for name, n, layout, n_byz, streaming, edits in [
        ("honest_only", 200, 0, 0, 0, b""),
        ("chain_two_byzantine", 289, 2, 2, 0, bytes([1, 0, 0, 3, 5, 1, 0, 9, 4, 2, 0, 1, 6, 0, 0, 0])),
        ("streaming_byzantine", 300, 3, 1, 1, bytes([2, 3, 0, 1, 9, 0, 0, 0, 5, 7, 0, 2])),
    ]:
        payload = struct.pack("<HBBQBHBBBBQ", n, 0, layout, 11, 8, 64, 3, n_byz, streaming, 3, 1000) + edits
        write_seed("snapshot_sync", f"{name}.bin", payload)

    # epoch_schedule: segment count, then per segment a kind byte and its fields; then probes.
    write_seed("epoch_schedule", "three_segments.bin", bytes([3, 1, 4, 0x10, 0, 2, 1, 6, 0x20, 0, 3, 0, 2, 12, 0x30, 0, 1, 4, 0]))
    write_seed("epoch_schedule", "raw_segments.bin", bytes([2, 0, 0, 5, 1, 0, 2, 1, 0, 3, 9, 3, 7, 0, 0]))
    # carried_opening: segment count, (k, width u16, start step, finality factor) per segment,
    # parent, gap, base fields, edit.
    write_seed("carried_opening", "one_segment.bin", bytes([0, 124, 0xD4, 0x04, 0, 1]) + struct.pack("<Q", 6001) + bytes([5]) + bytes(250))
    write_seed("carried_opening", "two_segments.bin", bytes([1, 8, 20, 0, 0, 1, 16, 40, 0, 3, 1]) + struct.pack("<Q", 333) + bytes([9]) + bytes(250))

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

    print(f"Seeded fuzz corpora for all 10 targets under {CORPUS}")


if __name__ == "__main__":
    main()
