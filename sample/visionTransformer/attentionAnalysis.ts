// Attention analysis utilities for Vision Transformer (DeiT-Tiny)
// Original extension implementing:
//   - Head-averaged CLS attention
//   - Attention Rollout (Abnar & Zuidema, 2020) with residual connection modeling
//   - Shannon entropy of CLS-to-patch attention (measures local vs. global focus)
//   - Highest-attention patch localization for causal occlusion testing
//
// All functions are pure and WebGPU-independent for deterministic unit testing.

export type AttentionMode = 'head' | 'mean' | 'rollout';

export interface AttentionConfig {
  numLayers: number;
  numHeads: number;
  numTokens: number; // 1 (CLS) + numPatches (196)
  gridSize: number;  // 14
}

/**
 * Normalize a 14x14 (196-element) attention vector into [0, 1] by max value.
 */
export function normalizeToUnit(values: Float32Array): Float32Array {
  const out = new Float32Array(values.length);
  let maxVal = 0;
  for (let i = 0; i < values.length; i++) {
    if (values[i] > maxVal) maxVal = values[i];
  }
  if (maxVal > 0) {
    for (let i = 0; i < values.length; i++) {
      out[i] = values[i] / maxVal;
    }
  }
  return out;
}

/**
 * Extract raw CLS -> spatial patch attention for a single (layer, head).
 */
export function extractSingleHeadCLS(
  attnWeights: Float32Array,
  cfg: AttentionConfig,
  layer: number,
  head: number
): Float32Array {
  const N = cfg.numTokens;
  const numPatches = N - 1;
  const offset = (layer * cfg.numHeads + head) * N * N;
  const out = new Float32Array(numPatches);
  for (let i = 0; i < numPatches; i++) {
    out[i] = attnWeights[offset + i + 1]; // skip CLS->CLS at index 0
  }
  return out;
}

/**
 * Average CLS -> spatial patch attention across all heads in a layer.
 */
export function computeHeadMeanCLS(
  attnWeights: Float32Array,
  cfg: AttentionConfig,
  layer: number
): Float32Array {
  const N = cfg.numTokens;
  const numPatches = N - 1;
  const out = new Float32Array(numPatches);
  for (let h = 0; h < cfg.numHeads; h++) {
    const offset = (layer * cfg.numHeads + h) * N * N;
    for (let i = 0; i < numPatches; i++) {
      out[i] += attnWeights[offset + i + 1];
    }
  }
  const inv = 1 / cfg.numHeads;
  for (let i = 0; i < numPatches; i++) {
    out[i] *= inv;
  }
  return out;
}

/**
 * Compute Attention Rollout from layer 0 through `targetLayer` (inclusive).
 *
 * For each layer l:
 *   A_bar[l] = (1 / H) * sum_h A[l, h]
 *   A_hat[l] = row_normalize(residualWeight * A_bar[l] + (1 - residualWeight) * I)
 *   R[l]     = A_hat[l] @ R[l - 1]
 *
 * Returns row 0 (CLS) over spatial patches 1..numPatches (length 196).
 *
 * To stay fast in JavaScript for N=197, only the CLS row vector is propagated
 * backwards from `targetLayer` down to layer 0:
 *   r = e_0^T  =>  for l = targetLayer..0: r = r @ A_hat[l]
 * This is mathematically identical to (A_hat[L] @ ... @ A_hat[0])[0, :]
 * while reducing complexity from O(L * N^3) to O(L * N^2) (~12x faster!).
 */
export function computeAttentionRollout(
  attnWeights: Float32Array,
  cfg: AttentionConfig,
  targetLayer: number,
  residualWeight = 0.5
): Float32Array {
  const N = cfg.numTokens;
  const H = cfg.numHeads;
  const stride = N * N;
  const invH = 1 / H;
  const idWeight = 1 - residualWeight;

  // Start with CLS basis vector e_0^T
  let vec = new Float32Array(N);
  vec[0] = 1.0;
  let next = new Float32Array(N);

  const clampedLayer = Math.max(0, Math.min(cfg.numLayers - 1, targetLayer));

  for (let l = clampedLayer; l >= 0; l--) {
    next.fill(0);
    const layerBase = l * H * stride;

    for (let i = 0; i < N; i++) {
      const vi = vec[i];
      if (vi === 0) continue;

      const rowBase = i * N;
      // Compute row sum of A_hat[l][i, :] (equals 1 if A_bar rows sum to 1,
      // but explicitly normalized for numerical robustness)
      let rowSum = 0;
      for (let j = 0; j < N; j++) {
        let a = 0;
        for (let h = 0; h < H; h++) {
          a += attnWeights[layerBase + h * stride + rowBase + j];
        }
        a = a * invH * residualWeight + (i === j ? idWeight : 0);
        rowSum += a;
      }

      const norm = rowSum > 0 ? vi / rowSum : 0;
      for (let j = 0; j < N; j++) {
        let a = 0;
        for (let h = 0; h < H; h++) {
          a += attnWeights[layerBase + h * stride + rowBase + j];
        }
        a = a * invH * residualWeight + (i === j ? idWeight : 0);
        next[j] += norm * a;
      }
    }

    // Swap buffers
    const tmp = vec;
    vec = next;
    next = tmp;
  }

  // Extract spatial patch attributions (skip CLS index 0)
  return vec.slice(1);
}

/**
 * Compute normalized Shannon entropy in [0, 1] of a non-negative attention vector.
 *   0.0 = maximally focused on a single patch
 *   1.0 = completely uniform across all patches
 */
export function computeAttentionEntropy(values: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    if (values[i] > 0) sum += values[i];
  }
  if (sum <= 0 || values.length <= 1) return 0;

  let h = 0;
  for (let i = 0; i < values.length; i++) {
    const p = values[i] / sum;
    if (p > 1e-12) {
      h -= p * Math.log(p);
    }
  }
  return h / Math.log(values.length);
}

/**
 * Locate the grid coordinates (row, col) of the highest-attention patch.
 */
export function findTopAttentionPatch(
  patchValues: Float32Array,
  gridSize: number
): { row: number; col: number; index: number; value: number } {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < patchValues.length; i++) {
    if (patchValues[i] > bestVal) {
      bestVal = patchValues[i];
      bestIdx = i;
    }
  }
  return {
    row: Math.floor(bestIdx / gridSize),
    col: bestIdx % gridSize,
    index: bestIdx,
    value: bestVal,
  };
}

/**
 * Extract spatial attention weights FROM any query token `queryToken` (0 = CLS,
 * 1..196 = spatial patch) to all spatial patches (1..196) for a single (layer, head).
 */
export function extractTokenAttention(
  attnWeights: Float32Array,
  cfg: AttentionConfig,
  layer: number,
  head: number,
  queryToken: number
): Float32Array {
  const N = cfg.numTokens;
  const numPatches = N - 1;
  const clampedToken = Math.max(0, Math.min(N - 1, queryToken));
  const offset = (layer * cfg.numHeads + head) * N * N + clampedToken * N;
  const out = new Float32Array(numPatches);
  for (let i = 0; i < numPatches; i++) {
    out[i] = attnWeights[offset + i + 1]; // skip CLS column at index 0
  }
  return out;
}

/**
 * Average spatial attention FROM any query token across all heads in a layer.
 */
export function computeTokenHeadMean(
  attnWeights: Float32Array,
  cfg: AttentionConfig,
  layer: number,
  queryToken: number
): Float32Array {
  const N = cfg.numTokens;
  const numPatches = N - 1;
  const clampedToken = Math.max(0, Math.min(N - 1, queryToken));
  const out = new Float32Array(numPatches);
  for (let h = 0; h < cfg.numHeads; h++) {
    const offset = (layer * cfg.numHeads + h) * N * N + clampedToken * N;
    for (let i = 0; i < numPatches; i++) {
      out[i] += attnWeights[offset + i + 1];
    }
  }
  const inv = 1 / cfg.numHeads;
  for (let i = 0; i < numPatches; i++) {
    out[i] *= inv;
  }
  return out;
}

/**
 * Return patch indices (0..numPatches-1) sorted from highest to lowest attribution.
 */
export function rankPatchesDescending(scores: Float32Array): number[] {
  const indices = Array.from({ length: scores.length }, (_, i) => i);
  indices.sort((a, b) => scores[b] - scores[a]);
  return indices;
}

/**
 * Compute normalized trapezoidal Area Under the Curve (AUC) for a deletion curve
 * sampled at ascending fractions x in [0, 1] with probabilities y.
 * Lower deletion AUC indicates a more faithful attribution map (removing
 * high-importance patches causes confidence to collapse faster).
 */
export function computeDeletionAUC(
  fractions: number[],
  probs: number[]
): number {
  if (fractions.length < 2 || fractions.length !== probs.length) return 0;
  let area = 0;
  for (let i = 1; i < fractions.length; i++) {
    const dx = fractions[i] - fractions[i - 1];
    area += 0.5 * (probs[i - 1] + probs[i]) * dx;
  }
  const span = fractions[fractions.length - 1] - fractions[0];
  return span > 0 ? area / span : 0;
}

/**
 * Deterministic Fisher-Yates shuffle using a linear congruential generator (LCG)
 * so the Random deletion baseline is reproducible across runs.
 */
export function seededShuffle(length: number, seed = 1337): number[] {
  const arr = Array.from({ length }, (_, i) => i);
  let state = seed >>> 0;
  for (let i = length - 1; i > 0; i--) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const j = state % (i + 1);
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

/**
 * Compute normalized Shannon entropy across ALL layers for the active mode
 * (`head`, `mean`, or `rollout`), returning an array of length `cfg.numLayers`.
 * Used to drive the live clickable Layer Entropy Filmstrip (L1..L12).
 */
export function computeLayerEntropyProfile(
  attnWeights: Float32Array,
  cfg: AttentionConfig,
  mode: AttentionMode,
  head = 0,
  queryToken = 0
): number[] {
  const profile: number[] = [];
  for (let l = 0; l < cfg.numLayers; l++) {
    let grid: Float32Array;
    if (mode === 'head') {
      grid =
        queryToken === 0
          ? extractSingleHeadCLS(attnWeights, cfg, l, head)
          : extractTokenAttention(attnWeights, cfg, l, head, queryToken);
    } else if (mode === 'mean') {
      grid =
        queryToken === 0
          ? computeHeadMeanCLS(attnWeights, cfg, l)
          : computeTokenHeadMean(attnWeights, cfg, l, queryToken);
    } else {
      grid = computeAttentionRollout(attnWeights, cfg, l, 0.5);
    }
    profile.push(computeAttentionEntropy(grid));
  }
  return profile;
}

/**
 * Compute a quick running summary for latency telemetry.
 */
export function summarizeLatencies(samples: number[]): {
  lastMs: number;
  medianMs: number;
  minMs: number;
  p95Ms: number;
} {
  if (samples.length === 0) {
    return { lastMs: 0, medianMs: 0, minMs: 0, p95Ms: 0 };
  }
  const sorted = [...samples].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const medianMs =
    sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
  const p95Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
  return {
    lastMs: samples[samples.length - 1],
    medianMs,
    minMs: sorted[0],
    p95Ms: sorted[p95Idx],
  };
}
