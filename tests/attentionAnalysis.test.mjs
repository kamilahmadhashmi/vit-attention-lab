import test from 'node:test';
import assert from 'node:assert/strict';

import {
  extractSingleHeadCLS,
  computeHeadMeanCLS,
  extractTokenAttention,
  computeTokenHeadMean,
  computeAttentionRollout,
  computeAttentionEntropy,
  computeLayerEntropyProfile,
  findTopAttentionPatch,
  rankPatchesDescending,
  computeDeletionAUC,
  seededShuffle,
  summarizeLatencies,
} from '../sample/visionTransformer/attentionAnalysis.ts';

function naiveRollout(attnWeights, cfg, targetLayer, residualWeight = 0.5) {
  const N = cfg.numTokens;
  const H = cfg.numHeads;
  const stride = N * N;

  const matMul = (A, B) => {
    const out = new Float32Array(N * N);
    for (let i = 0; i < N; i++) {
      for (let k = 0; k < N; k++) {
        const aik = A[i * N + k];
        for (let j = 0; j < N; j++) {
          out[i * N + j] += aik * B[k * N + j];
        }
      }
    }
    return out;
  };

  let R = new Float32Array(N * N);
  for (let i = 0; i < N; i++) R[i * N + i] = 1;

  for (let l = 0; l <= targetLayer; l++) {
    const Ahat = new Float32Array(N * N);
    for (let i = 0; i < N; i++) {
      let rowSum = 0;
      for (let j = 0; j < N; j++) {
        let avg = 0;
        for (let h = 0; h < H; h++) {
          avg += attnWeights[(l * H + h) * stride + i * N + j];
        }
        avg /= H;
        const val = residualWeight * avg + (i === j ? 1 - residualWeight : 0);
        Ahat[i * N + j] = val;
        rowSum += val;
      }
      for (let j = 0; j < N; j++) Ahat[i * N + j] /= rowSum;
    }
    R = matMul(Ahat, R);
  }
  return R.slice(1, N);
}

test('extractSingleHeadCLS skips CLS-to-CLS weight', () => {
  const cfg = { numLayers: 1, numHeads: 2, numTokens: 5, gridSize: 2 };
  const attn = new Float32Array(1 * 2 * 5 * 5);
  // Head 1, row 0: [0.99, 0.1, 0.2, 0.3, 0.4]
  const base = 1 * 25;
  attn[base + 0] = 0.99;
  attn[base + 1] = 0.1;
  attn[base + 2] = 0.2;
  attn[base + 3] = 0.3;
  attn[base + 4] = 0.4;

  const out = extractSingleHeadCLS(attn, cfg, 0, 1);
  assert.equal(out.length, 4);
  assert.ok(Math.abs(out[0] - 0.1) < 1e-6);
  assert.ok(Math.abs(out[3] - 0.4) < 1e-6);
});

test('computeHeadMeanCLS averages across heads', () => {
  const cfg = { numLayers: 1, numHeads: 2, numTokens: 5, gridSize: 2 };
  const attn = new Float32Array(2 * 25);
  attn[1] = 0.2; attn[2] = 0.4; attn[3] = 0.6; attn[4] = 0.8;
  attn[26] = 0.4; attn[27] = 0.2; attn[28] = 0.0; attn[29] = 0.2;

  const out = computeHeadMeanCLS(attn, cfg, 0);
  const expected = [0.3, 0.3, 0.3, 0.5];
  for (let i = 0; i < 4; i++) {
    assert.ok(Math.abs(out[i] - expected[i]) < 1e-6);
  }
});

test('O(L*N^2) computeAttentionRollout matches naive O(L*N^3) matrix product', () => {
  const cfg = { numLayers: 4, numHeads: 3, numTokens: 6, gridSize: 2 };
  const attn = new Float32Array(cfg.numLayers * cfg.numHeads * cfg.numTokens * cfg.numTokens);

  // Deterministic pseudo-random row-stochastic attention matrices
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };
  const N = cfg.numTokens;
  for (let l = 0; l < cfg.numLayers; l++) {
    for (let h = 0; h < cfg.numHeads; h++) {
      for (let i = 0; i < N; i++) {
        let sum = 0;
        const base = (l * cfg.numHeads + h) * N * N + i * N;
        for (let j = 0; j < N; j++) {
          const v = rand() + 0.01;
          attn[base + j] = v;
          sum += v;
        }
        for (let j = 0; j < N; j++) attn[base + j] /= sum;
      }
    }
  }

  for (let target = 0; target < cfg.numLayers; target++) {
    const fast = computeAttentionRollout(attn, cfg, target, 0.5);
    const ref = naiveRollout(attn, cfg, target, 0.5);
    assert.equal(fast.length, ref.length);
    for (let i = 0; i < fast.length; i++) {
      assert.ok(
        Math.abs(fast[i] - ref[i]) < 1e-5,
        `layer=${target} idx=${i}: fast=${fast[i]} ref=${ref[i]}`
      );
    }
  }
});

test('computeAttentionEntropy handles focused and uniform distributions', () => {
  const focused = new Float32Array([1, 0, 0, 0]);
  const uniform = new Float32Array([0.25, 0.25, 0.25, 0.25]);
  assert.ok(Math.abs(computeAttentionEntropy(focused) - 0) < 1e-6);
  assert.ok(Math.abs(computeAttentionEntropy(uniform) - 1) < 1e-6);
});

test('findTopAttentionPatch locates correct grid row and col', () => {
  const grid = new Float32Array(16);
  grid[11] = 0.92; // row 2, col 3 in 4x4 grid
  const peak = findTopAttentionPatch(grid, 4);
  assert.deepEqual(peak, { row: 2, col: 3, index: 11, value: grid[11] });
});

test('summarizeLatencies computes exact stats', () => {
  const stats = summarizeLatencies([100, 50, 80, 70, 90]);
  assert.equal(stats.lastMs, 90);
  assert.equal(stats.minMs, 50);
  assert.equal(stats.medianMs, 80);
  assert.equal(stats.p95Ms, 100);
});

test('extractTokenAttention reads arbitrary query token row', () => {
  const cfg = { numLayers: 1, numHeads: 1, numTokens: 5, gridSize: 2 };
  const attn = new Float32Array(25);
  // Row 3 (patch 2): [0.05, 0.1, 0.2, 0.4, 0.25]
  const rowBase = 3 * 5;
  attn[rowBase + 0] = 0.05;
  attn[rowBase + 1] = 0.1;
  attn[rowBase + 2] = 0.2;
  attn[rowBase + 3] = 0.4;
  attn[rowBase + 4] = 0.25;
  const out = extractTokenAttention(attn, cfg, 0, 0, 3);
  assert.equal(out.length, 4);
  assert.ok(Math.abs(out[0] - 0.1) < 1e-6);
  assert.ok(Math.abs(out[2] - 0.4) < 1e-6);
});

test('computeTokenHeadMean averages query token row across heads', () => {
  const cfg = { numLayers: 1, numHeads: 2, numTokens: 4, gridSize: 1 };
  const attn = new Float32Array(2 * 16);
  // Head 0 row 2: [0, 0.2, 0.4, 0.6], Head 1 row 2: [0, 0.6, 0.2, 0.2]
  attn[2 * 4 + 1] = 0.2; attn[2 * 4 + 2] = 0.4; attn[2 * 4 + 3] = 0.6;
  attn[16 + 2 * 4 + 1] = 0.6; attn[16 + 2 * 4 + 2] = 0.2; attn[16 + 2 * 4 + 3] = 0.2;
  const out = computeTokenHeadMean(attn, cfg, 0, 2);
  assert.ok(Math.abs(out[0] - 0.4) < 1e-6);
  assert.ok(Math.abs(out[1] - 0.3) < 1e-6);
  assert.ok(Math.abs(out[2] - 0.4) < 1e-6);
});

test('rankPatchesDescending and computeDeletionAUC are exact', () => {
  const scores = new Float32Array([0.1, 0.9, 0.4, 0.6]);
  assert.deepEqual(rankPatchesDescending(scores), [1, 3, 2, 0]);
  // Constant curve y=0.5 over [0, 0.5, 1] -> AUC = 0.5
  assert.ok(Math.abs(computeDeletionAUC([0, 0.5, 1], [0.5, 0.5, 0.5]) - 0.5) < 1e-6);
  // Linear decay from 1 -> 0 -> AUC = 0.5
  assert.ok(Math.abs(computeDeletionAUC([0, 0.5, 1], [1.0, 0.5, 0.0]) - 0.5) < 1e-6);
  // Fast drop [1, 0, 0] -> AUC = 0.25
  assert.ok(Math.abs(computeDeletionAUC([0, 0.5, 1], [1.0, 0.0, 0.0]) - 0.25) < 1e-6);
});

test('seededShuffle is deterministic and preserves all indices', () => {
  const a = seededShuffle(20, 42);
  const b = seededShuffle(20, 42);
  assert.deepEqual(a, b);
  assert.deepEqual([...a].sort((x, y) => x - y), Array.from({ length: 20 }, (_, i) => i));
});

test('computeLayerEntropyProfile returns one valid normalized entropy per layer', () => {
  const cfg = { numLayers: 3, numHeads: 2, numTokens: 5, gridSize: 2 };
  const N = cfg.numTokens;
  const attn = new Float32Array(cfg.numLayers * cfg.numHeads * N * N);
  // Layer 0: sharp focus on patch 1; Layer 1: uniform; Layer 2: sharp focus on patch 3
  for (let h = 0; h < cfg.numHeads; h++) {
    attn[(0 * cfg.numHeads + h) * N * N + 1] = 1.0;
    for (let j = 1; j < N; j++) {
      attn[(1 * cfg.numHeads + h) * N * N + j] = 0.25;
    }
    attn[(2 * cfg.numHeads + h) * N * N + 3] = 1.0;
  }
  const prof = computeLayerEntropyProfile(attn, cfg, 'mean');
  assert.equal(prof.length, 3);
  assert.ok(Math.abs(prof[0] - 0) < 1e-6);
  assert.ok(Math.abs(prof[1] - 1) < 1e-6);
  assert.ok(Math.abs(prof[2] - 0) < 1e-6);
});
