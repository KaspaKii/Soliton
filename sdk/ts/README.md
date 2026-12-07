# `sdk/ts/`: TypeScript / ESM light-client SDK

A typed wrapper around `kaspa-epmt-wasm` (Spec v2.4), with no dependencies. It converts between hex and bytes, encodes the 36-byte outpoint key (`makeOutpointKey`), flattens epoch schedules, and applies the light-client rule of Spec Section 8.5 (`carried_parent_blue_scores`).

## Quick Example

```ts
import init, * as wasm from "../../wasm-test/pkg-web/kaspa_epmt_wasm.js";
import { makeOutpointKey, verifyCarriedProof } from "./index.mjs";

await init();
const res = verifyCarriedProof(wasm, {
  headerCommitment: carrierHeaderCommitmentHex,
  carrierBlueScore: 100_002n,
  ghostdagK: 124n,
  epochConfig: 1_000n, // or an EpochSegment[] array across BPS hard forks
  key: makeOutpointKey(txidHex, 0),
  proof: proofHex,
});
console.log(res.isMember, res.entryHex, res.matchedParentBlueScore);
```

## Run Node.js Tests

```bash
wasm-pack build crates/kaspa-epmt-wasm --target nodejs --out-dir ../../wasm-test/pkg-node
node sdk/ts/test_sdk_node.mjs
```
