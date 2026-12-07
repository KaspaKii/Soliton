export type BytesLike = Uint8Array | string;

export interface EpochSegment {
  startBlueScore: bigint | number;
  startEpochId: bigint | number;
  epochWidth: bigint | number;
}

export type EpochConfig = bigint | number | readonly EpochSegment[] | BigUint64Array;

export interface EpmtWasmModule {
  carried_parent_blue_scores_wasm(carrierBlueScore: bigint, ghostdagK: bigint, epochWidth: bigint): BigUint64Array;
  carried_parent_blue_scores_sched_wasm(carrierBlueScore: bigint, ghostdagK: bigint, scheduleFlat: BigUint64Array): BigUint64Array;
  verify_opening_wasm(opening: Uint8Array, headerCommitment: Uint8Array, parentBlueScore: bigint, epochWidth: bigint, expectedBaseBlockHash: Uint8Array): string;
  verify_opening_sched_wasm(opening: Uint8Array, headerCommitment: Uint8Array, parentBlueScore: bigint, scheduleFlat: BigUint64Array, expectedBaseBlockHash: Uint8Array): string;
  verify_proof_wasm(headerCommitment: Uint8Array, parentBlueScore: bigint, epochWidth: bigint, key: Uint8Array, proof: Uint8Array): string;
  verify_proof_sched_wasm(headerCommitment: Uint8Array, parentBlueScore: bigint, scheduleFlat: BigUint64Array, key: Uint8Array, proof: Uint8Array): string;
  verify_batch_proof_wasm(headerCommitment: Uint8Array, parentBlueScore: bigint, epochWidth: bigint, keysConcat: Uint8Array, proof: Uint8Array): string;
  verify_batch_proof_sched_wasm(headerCommitment: Uint8Array, parentBlueScore: bigint, scheduleFlat: BigUint64Array, keysConcat: Uint8Array, proof: Uint8Array): string;
  verify_delta_event_proof_wasm(headerCommitment: Uint8Array, parentBlueScore: bigint, epochWidth: bigint, key: Uint8Array, proof: Uint8Array): string;
  verify_delta_event_proof_sched_wasm(headerCommitment: Uint8Array, parentBlueScore: bigint, scheduleFlat: BigUint64Array, key: Uint8Array, proof: Uint8Array): string;
}

export interface CarriedOpeningResult {
  valid: true;
  baseRoot: string;
  baseCount: number;
  baseBytes: number;
  baseBlockHash: string;
  baseBlueScore: number;
  matchedParentBlueScore: bigint;
}

export interface CarriedProofResult {
  valid: true;
  isMember: boolean;
  entryHex: string | null;
  baseBlockHash: string;
  baseBlueScore: number;
  matchedParentBlueScore: bigint;
}

export interface CarriedBatchProofResult {
  valid: true;
  entriesHex: Array<string | null>;
  baseBlockHash: string;
  baseBlueScore: number;
  matchedParentBlueScore: bigint;
}

export interface CarriedDeltaEventResult {
  valid: true;
  epochSlot: "delta_curr" | "delta_prev";
  eventKind: "removal" | "addition";
  blockHash: string;
  blockBlueScore: number;
  entryHex: string | null;
  matchedParentBlueScore: bigint;
}

export function hexToBytes(hex: string): Uint8Array;
export function bytesToHex(bytes: Uint8Array): string;
export function makeOutpointKey(txidHex: string, index: number | bigint): Uint8Array;
export function encodeScheduleFlat(segments: readonly EpochSegment[]): BigUint64Array;

export function carriedParentCandidates(
  wasm: EpmtWasmModule,
  carrierBlueScore: bigint | number,
  ghostdagK: bigint | number,
  epochConfig: EpochConfig,
): bigint[];

export function verifyCarriedOpening(
  wasm: EpmtWasmModule,
  params: {
    opening: BytesLike;
    headerCommitment: BytesLike;
    carrierBlueScore: bigint | number;
    ghostdagK: bigint | number;
    epochConfig: EpochConfig;
    /** The base block being synced to (the pruning point, Spec Section 9.6 step 1). */
    expectedBaseBlockHash: BytesLike;
  },
): CarriedOpeningResult;

export function verifyCarriedProof(
  wasm: EpmtWasmModule,
  params: {
    headerCommitment: BytesLike;
    carrierBlueScore: bigint | number;
    ghostdagK: bigint | number;
    epochConfig: EpochConfig;
    key: BytesLike;
    proof: BytesLike;
  },
): CarriedProofResult;

export function verifyCarriedBatchProof(
  wasm: EpmtWasmModule,
  params: {
    headerCommitment: BytesLike;
    carrierBlueScore: bigint | number;
    ghostdagK: bigint | number;
    epochConfig: EpochConfig;
    keys: readonly BytesLike[];
    proof: BytesLike;
  },
): CarriedBatchProofResult;

export function verifyCarriedDeltaEventProof(
  wasm: EpmtWasmModule,
  params: {
    headerCommitment: BytesLike;
    carrierBlueScore: bigint | number;
    ghostdagK: bigint | number;
    epochConfig: EpochConfig;
    key: BytesLike;
    proof: BytesLike;
  },
): CarriedDeltaEventResult;
