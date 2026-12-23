// Vision Transformer (DeiT-Tiny) — WebGPU Compute Inference + Attention Lab
//
// Upstream baseline: lyonsno/webgpu-vit-attention (BSD-3-Clause License).
// Original extensions added in this fork:
//   1. Attention mode switching: Single Head, Head Mean, and Attention Rollout
//      (Abnar & Zuidema, 2020) using O(L*N^2) CLS-row backward propagation.
//   2. Normalized Shannon entropy readout for measuring attention concentration.
//   3. Interactive causal patch occlusion (click-to-occlude + auto peak masking)
//      reporting live Top-1 probability drop (delta vs. unoccluded baseline).
//   4. Latency telemetry (last / median / min) and INT8 vs. FP32 memory stats.

import {
  quitIfAdapterNotAvailable,
  quitIfWebGPUNotAvailableOrMissingFeatures,
  quitIfLimitLessThan,
} from '../util';
import { loadWeights, DEIT_CONFIG } from './weights';
import { VitInference } from './inference';
import { AttentionVisualizer, topK, loadImageNetLabels } from './visualize';
import {
  type AttentionMode,
  type AttentionConfig,
  extractSingleHeadCLS,
  computeHeadMeanCLS,
  extractTokenAttention,
  computeTokenHeadMean,
  computeAttentionRollout,
  computeAttentionEntropy,
  findTopAttentionPatch,
  rankPatchesDescending,
  computeDeletionAUC,
  seededShuffle,
  summarizeLatencies,
} from './attentionAnalysis';

const C = DEIT_CONFIG;
const GRID_SIZE = C.imgSize / C.patchSize; // 14
const ATTN_CFG: AttentionConfig = {
  numLayers: C.numLayers,
  numHeads: C.numHeads,
  numTokens: C.numTokens,
  gridSize: GRID_SIZE,
};

// DOM elements
const canvas = document.querySelector('#canvas') as HTMLCanvasElement;
const dropZone = document.querySelector('#dropZone') as HTMLDivElement;
const layerSlider = document.querySelector('#layerSlider') as HTMLInputElement;
const headSlider = document.querySelector('#headSlider') as HTMLInputElement;
const headRow = document.querySelector('#headRow') as HTMLDivElement;
const alphaSlider = document.querySelector('#alphaSlider') as HTMLInputElement;
const layerValue = document.querySelector('#layerValue') as HTMLSpanElement;
const headValue = document.querySelector('#headValue') as HTMLSpanElement;
const alphaValue = document.querySelector('#alphaValue') as HTMLSpanElement;
const modeButtons = document.querySelector('#modeButtons') as HTMLDivElement;
const occludeToggleBtn = document.querySelector('#occludeToggleBtn') as HTMLButtonElement;
const patchInspectBtn = document.querySelector('#patchInspectBtn') as HTMLButtonElement;
const occludePeakBtn = document.querySelector('#occludePeakBtn') as HTMLButtonElement;
const resetBtn = document.querySelector('#resetBtn') as HTMLButtonElement;
const uploadBtn = document.querySelector('#uploadBtn') as HTMLButtonElement;
const runFaithfulnessBtn = document.querySelector('#runFaithfulnessBtn') as HTMLButtonElement;
const deletionChart = document.querySelector('#deletionChart') as unknown as SVGSVGElement;
const benchLegend = document.querySelector('#benchLegend') as HTMLDivElement;
const patchStatusDiv = document.querySelector('#patchStatus') as HTMLDivElement;
const resultsDiv = document.querySelector('#results') as HTMLDivElement;
const ablationDiv = document.querySelector('#ablationStatus') as HTMLDivElement;
const statusDiv = document.querySelector('#status') as HTMLDivElement;
const metricLatency = document.querySelector('#metricLatency') as HTMLSpanElement;
const metricEntropy = document.querySelector('#metricEntropy') as HTMLSpanElement;
const metricAdapter = document.querySelector('#metricAdapter') as HTMLSpanElement;
const metricMemory = document.querySelector('#metricMemory') as HTMLSpanElement;
const sampleImagesDiv = document.querySelector('#sampleImages') as HTMLDivElement;

// WebGPU init
const adapter = await navigator.gpu?.requestAdapter({
  featureLevel: 'compatibility',
});
quitIfAdapterNotAvailable(adapter);

const limits: Record<string, GPUSize32> = {};
quitIfLimitLessThan(adapter, 'maxComputeWorkgroupSizeX', 256, limits);
quitIfLimitLessThan(adapter, 'maxComputeInvocationsPerWorkgroup', 256, limits);
const device = await adapter.requestDevice({ requiredLimits: limits });
quitIfWebGPUNotAvailableOrMissingFeatures(adapter, device);

// Display adapter name if available
const adapterInfo = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
if (adapterInfo) {
  const parts = [adapterInfo.vendor, adapterInfo.architecture || adapterInfo.description].filter(Boolean);
  metricAdapter.textContent = parts.length > 0 ? parts.join(' · ') : 'WebGPU Ready';
} else {
  metricAdapter.textContent = 'WebGPU Ready';
}

canvas.width = C.imgSize * 2;
canvas.height = C.imgSize * 2;

const context = canvas.getContext('webgpu')!;
const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format: presentationFormat });

// --- Initialize components ---
const inference = new VitInference(device);
const visualizer = new AttentionVisualizer(device, context, presentationFormat);
visualizer.initialize();

// --- State ---
let labels: string[] = [];
let modelReady = false;
let currentAttnWeights: Float32Array | null = null;
let currentMode: AttentionMode = 'rollout';
let currentGrid: Float32Array | null = null;
let interactionMode: 'upload' | 'mask' | 'patch' = 'upload';
let selectedQueryToken = 0; // 0 = CLS, 1..196 = spatial patch token

// Source image cache (pre-cropped 224x224 canvas) for non-destructive occlusion
const sourceCanvas = document.createElement('canvas');
sourceCanvas.width = C.imgSize;
sourceCanvas.height = C.imgSize;
const sourceCtx = sourceCanvas.getContext('2d')!;
let hasSourceImage = false;

// Active occlusion boxes in 224x224 pixel coordinates
interface MaskBox {
  x: number;
  y: number;
  size: number;
}
let occlusionMasks: MaskBox[] = [];

// Unoccluded baseline prediction for causal ablation comparison
let baselineTop: { label: string; probability: number; index: number } | null = null;
const latencySamples: number[] = [];

// --- Load weights and labels ---
statusDiv.textContent = 'Loading quantized DeiT-Tiny weights (5.8 MB INT8)...';

try {
  const [weights, loadedLabels] = await Promise.all([
    loadWeights('../../assets/models/deit-tiny-int8.bin'),
    loadImageNetLabels('../../assets/models/imagenet-labels.json'),
  ]);
  labels = loadedLabels;

  // Measure actual FP32 dequantized tensor bytes uploaded to GPU
  let fp32Bytes = 0;
  for (const t of weights.tensors.values()) {
    fp32Bytes += t.data.byteLength;
  }
  metricMemory.textContent = `5.8 MB INT8 → ${(fp32Bytes / (1024 * 1024)).toFixed(1)} MB FP32`;

  await inference.initialize(weights);
  modelReady = true;
  statusDiv.textContent = 'Ready. Drop an image or choose a sample.';
} catch (e) {
  statusDiv.textContent = `Failed to load: ${
    e instanceof Error ? e.message : String(e)
  }`;
  console.error(e);
}

// --- Image preprocessing ---
function storeSourceImage(img: HTMLImageElement | HTMLCanvasElement) {
  const scale = Math.max(C.imgSize / img.width, C.imgSize / img.height);
  const sw = img.width * scale;
  const sh = img.height * scale;
  const sx = (C.imgSize - sw) / 2;
  const sy = (C.imgSize - sh) / 2;
  sourceCtx.clearRect(0, 0, C.imgSize, C.imgSize);
  sourceCtx.drawImage(img, sx, sy, sw, sh);
  hasSourceImage = true;
}

function buildMaskedInput(): {
  normalized: Float32Array;
  rgba: Uint8ClampedArray;
} {
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = C.imgSize;
  tmpCanvas.height = C.imgSize;
  const ctx = tmpCanvas.getContext('2d')!;
  ctx.drawImage(sourceCanvas, 0, 0);

  // Paint occlusion boxes with ImageNet mean gray (neutral after normalization)
  if (occlusionMasks.length > 0) {
    ctx.fillStyle = 'rgb(124, 116, 104)';
    for (const box of occlusionMasks) {
      ctx.fillRect(box.x, box.y, box.size, box.size);
    }
  }

  const imageData = ctx.getImageData(0, 0, C.imgSize, C.imgSize);
  const rgba = imageData.data;

  // ImageNet normalization: (pixel/255 - mean) / std
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const normalized = new Float32Array(C.imgSize * C.imgSize * C.channels);
  for (let i = 0; i < C.imgSize * C.imgSize; i++) {
    for (let c = 0; c < 3; c++) {
      normalized[i * 3 + c] =
        (rgba[i * 4 + c] / 255.0 - mean[c]) / std[c];
    }
  }

  return { normalized, rgba };
}

// --- Attention rendering & entropy readout ---
function updateVisualization() {
  if (!currentAttnWeights) return;
  const layer = parseInt(layerSlider.value, 10);
  const head = parseInt(headSlider.value, 10);

  let grid: Float32Array;
  if (currentMode === 'head') {
    grid = selectedQueryToken === 0
      ? extractSingleHeadCLS(currentAttnWeights, ATTN_CFG, layer, head)
      : extractTokenAttention(currentAttnWeights, ATTN_CFG, layer, head, selectedQueryToken);
  } else if (currentMode === 'mean') {
    grid = selectedQueryToken === 0
      ? computeHeadMeanCLS(currentAttnWeights, ATTN_CFG, layer)
      : computeTokenHeadMean(currentAttnWeights, ATTN_CFG, layer, selectedQueryToken);
  } else {
    grid = computeAttentionRollout(currentAttnWeights, ATTN_CFG, layer, 0.5);
  }
  currentGrid = grid;

  if (selectedQueryToken === 0 || currentMode === 'rollout') {
    patchStatusDiv.textContent =
      currentMode === 'rollout'
        ? 'Query token: CLS (Rollout propagates across layers 1→L).'
        : 'Query token: CLS (global). Toggle "Patch Mode" and click any patch to inspect token-to-patch attention.';
  } else {
    const pIdx = selectedQueryToken - 1;
    const pr = Math.floor(pIdx / GRID_SIZE);
    const pc = pIdx % GRID_SIZE;
    patchStatusDiv.textContent =
      `Query token: patch (${pr}, ${pc}) [idx ${pIdx}] → showing where this patch attends in layer ${layer + 1}.`;
  }

  const entropy = computeAttentionEntropy(grid);
  const focusLabel =
    entropy < 0.65 ? 'Focused' : entropy < 0.85 ? 'Balanced' : 'Diffuse';
  metricEntropy.textContent = `${entropy.toFixed(2)} (${focusLabel})`;

  visualizer.updateAttentionGrid(grid);
  visualizer.render();
}

// --- Render Top-K prediction bars ---
function renderPredictions(
  predictions: Array<{ label: string; probability: number; index: number }>,
  logits: Float32Array
) {
  resultsDiv.replaceChildren();
  for (const p of predictions) {
    const pct = p.probability * 100;
    const row = document.createElement('div');
    row.className = 'prediction';

    const header = document.createElement('div');
    header.className = 'prediction-header';
    const labelSpan = document.createElement('span');
    labelSpan.textContent = p.label;
    const probSpan = document.createElement('span');
    probSpan.className = 'prob';
    probSpan.textContent = `${pct.toFixed(1)}%`;
    header.append(labelSpan, probSpan);

    const barTrack = document.createElement('div');
    barTrack.className = 'bar-track';
    const barFill = document.createElement('div');
    barFill.className = 'bar-fill';
    barFill.style.width = `${Math.min(100, Math.max(1, pct))}%`;
    barTrack.appendChild(barFill);

    row.append(header, barTrack);
    resultsDiv.appendChild(row);
  }

  // Update causal ablation readout
  if (occlusionMasks.length === 0 || !baselineTop) {
    ablationDiv.textContent =
      'Ablation: baseline (no occluded patches). Click "Occlude Peak" or toggle click-masking.';
    ablationDiv.classList.remove('active-drop');
  } else {
    // Recompute probability of the original baseline class under occlusion
    let maxLogit = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    let expSum = 0;
    for (let i = 0; i < logits.length; i++) {
      expSum += Math.exp(logits[i] - maxLogit);
    }
    const baseProbNow = Math.exp(logits[baselineTop.index] - maxLogit) / expSum;
    const deltaPts = (baseProbNow - baselineTop.probability) * 100;
    const sign = deltaPts > 0 ? '+' : '';
    ablationDiv.textContent =
      `Causal Ablation (${occlusionMasks.length} mask${occlusionMasks.length > 1 ? 's' : ''}): ` +
      `"${baselineTop.label}" ${(baselineTop.probability * 100).toFixed(1)}% → ` +
      `${(baseProbNow * 100).toFixed(1)}% (${sign}${deltaPts.toFixed(1)} pp)`;
    ablationDiv.classList.toggle('active-drop', deltaPts < -5);
  }
}

// --- Run inference ---
let isRunning = false;
async function runInferenceOnCurrentSource(isBaseline: boolean) {
  if (isRunning || !modelReady || !hasSourceImage) return;
  isRunning = true;
  try {
    statusDiv.textContent = 'Running WebGPU compute pass...';
    const { normalized, rgba } = buildMaskedInput();

    visualizer.uploadImage(rgba, C.imgSize, C.imgSize);
    inference.uploadImage(normalized);

    const { logits, attnWeights, elapsedMs } = await inference.run();
    currentAttnWeights = attnWeights;

    latencySamples.push(elapsedMs);
    if (latencySamples.length > 30) latencySamples.shift();
    const stats = summarizeLatencies(latencySamples);
    metricLatency.textContent = `${stats.lastMs.toFixed(0)}ms (med ${stats.medianMs.toFixed(0)} · min ${stats.minMs.toFixed(0)})`;

    const predictions = topK(logits, labels, 5);
    if (isBaseline) {
      baselineTop = predictions[0] ?? null;
    }
    renderPredictions(predictions, logits);
    updateVisualization();

    statusDiv.textContent = `Done in ${elapsedMs.toFixed(0)} ms · Layer ${parseInt(layerSlider.value, 10) + 1} · ${currentMode.toUpperCase()}`;
  } finally {
    isRunning = false;
  }
}

async function classifyNewImage(img: HTMLImageElement | HTMLCanvasElement) {
  occlusionMasks = [];
  baselineTop = null;
  storeSourceImage(img);
  await runInferenceOnCurrentSource(true);
}

// --- Mode selector ---
function setMode(mode: AttentionMode) {
  currentMode = mode;
  modeButtons.querySelectorAll('button').forEach((btn) => {
    btn.classList.toggle('active', btn.getAttribute('data-mode') === mode);
  });
  headRow.style.opacity = mode === 'head' ? '1' : '0.4';
  headSlider.disabled = mode !== 'head';
  updateVisualization();
}

modeButtons.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest('button');
  if (!btn) return;
  const mode = btn.getAttribute('data-mode') as AttentionMode | null;
  if (mode) setMode(mode);
});

// --- Slider handlers ---
layerSlider.addEventListener('input', () => {
  layerValue.textContent = String(parseInt(layerSlider.value, 10) + 1);
  updateVisualization();
});

headSlider.addEventListener('input', () => {
  headValue.textContent = String(parseInt(headSlider.value, 10) + 1);
  if (currentMode === 'head') {
    updateVisualization();
  }
});

alphaSlider.addEventListener('input', () => {
  const alpha = parseInt(alphaSlider.value, 10);
  alphaValue.textContent = `${alpha}%`;
  visualizer.setOverlayAlpha(alpha / 100);
  if (currentAttnWeights) {
    visualizer.render();
  }
});

// --- Interaction mode helpers (upload vs. mask vs. patch inspect) ---
function setInteractionMode(mode: 'upload' | 'mask' | 'patch') {
  interactionMode = mode;
  occludeToggleBtn.classList.toggle('active', mode === 'mask');
  patchInspectBtn.classList.toggle('active', mode === 'patch');
  occludeToggleBtn.textContent = mode === 'mask' ? 'Mask Mode: ON' : 'Mask Mode';
  patchInspectBtn.textContent = mode === 'patch' ? 'Patch Mode: ON' : 'Patch Mode';
  canvas.style.cursor = mode === 'upload' ? 'pointer' : 'crosshair';
}

occludeToggleBtn.addEventListener('click', () => {
  setInteractionMode(interactionMode === 'mask' ? 'upload' : 'mask');
});

patchInspectBtn.addEventListener('click', () => {
  const next = interactionMode === 'patch' ? 'upload' : 'patch';
  setInteractionMode(next);
  if (next === 'patch' && currentMode === 'rollout') {
    setMode('mean');
  }
});

occludePeakBtn.addEventListener('click', async () => {
  if (!currentGrid || !hasSourceImage) return;
  const peak = findTopAttentionPatch(currentGrid, GRID_SIZE);
  // Mask a 32x32 region centered on the highest-attention 16x16 patch
  const boxSize = C.patchSize * 2;
  const cx = peak.col * C.patchSize + C.patchSize / 2;
  const cy = peak.row * C.patchSize + C.patchSize / 2;
  const x = Math.max(0, Math.min(C.imgSize - boxSize, Math.round(cx - boxSize / 2)));
  const y = Math.max(0, Math.min(C.imgSize - boxSize, Math.round(cy - boxSize / 2)));
  occlusionMasks.push({ x, y, size: boxSize });
  await runInferenceOnCurrentSource(false);
});

resetBtn.addEventListener('click', async () => {
  if (!hasSourceImage) return;
  occlusionMasks = [];
  selectedQueryToken = 0;
  await runInferenceOnCurrentSource(true);
});

// --- Deletion Curve Faithfulness Benchmark ---
function softmaxProbAtIndex(logits: Float32Array, targetIdx: number): number {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    sum += Math.exp(logits[i] - maxLogit);
  }
  return Math.exp(logits[targetIdx] - maxLogit) / sum;
}

function buildNormalizedFromPatches(maskedPatchIndices: number[]): Float32Array {
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = C.imgSize;
  tmpCanvas.height = C.imgSize;
  const ctx = tmpCanvas.getContext('2d')!;
  ctx.drawImage(sourceCanvas, 0, 0);

  if (maskedPatchIndices.length > 0) {
    ctx.fillStyle = 'rgb(124, 116, 104)';
    for (const idx of maskedPatchIndices) {
      const r = Math.floor(idx / GRID_SIZE);
      const c = idx % GRID_SIZE;
      ctx.fillRect(c * C.patchSize, r * C.patchSize, C.patchSize, C.patchSize);
    }
  }

  const rgba = ctx.getImageData(0, 0, C.imgSize, C.imgSize).data;
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const normalized = new Float32Array(C.imgSize * C.imgSize * C.channels);
  for (let i = 0; i < C.imgSize * C.imgSize; i++) {
    for (let c = 0; c < 3; c++) {
      normalized[i * 3 + c] = (rgba[i * 4 + c] / 255.0 - mean[c]) / std[c];
    }
  }
  return normalized;
}

interface CurveSeries {
  name: string;
  color: string;
  probs: number[];
  auc: number;
}

function renderDeletionChart(fractions: number[], series: CurveSeries[]) {
  const ns = 'http://www.w3.org/2000/svg';
  deletionChart.replaceChildren();

  const W = 360;
  const H = 135;
  const padL = 32;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const mk = (tag: string, attrs: Record<string, string>) => {
    const el = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  };

  // Grid lines & axes
  for (const frac of [0, 0.5, 1]) {
    const y = padT + (1 - frac) * plotH;
    deletionChart.appendChild(
      mk('line', {
        x1: String(padL),
        y1: String(y),
        x2: String(padL + plotW),
        y2: String(y),
        stroke: '#252c3b',
        'stroke-width': '1',
      })
    );
    const label = mk('text', {
      x: String(padL - 5),
      y: String(y + 3),
      fill: '#8b95a8',
      'font-size': '9',
      'text-anchor': 'end',
    });
    label.textContent = `${Math.round(frac * 100)}%`;
    deletionChart.appendChild(label);
  }

  for (const f of fractions) {
    const x = padL + f * plotW;
    const label = mk('text', {
      x: String(x),
      y: String(H - 6),
      fill: '#8b95a8',
      'font-size': '9',
      'text-anchor': 'middle',
    });
    label.textContent = `${Math.round(f * 100)}%`;
    deletionChart.appendChild(label);
  }

  // Series lines
  for (const s of series) {
    const points = fractions
      .map((f, i) => `${(padL + f * plotW).toFixed(1)},${(padT + (1 - s.probs[i]) * plotH).toFixed(1)}`)
      .join(' ');
    deletionChart.appendChild(
      mk('polyline', {
        fill: 'none',
        stroke: s.color,
        'stroke-width': '2',
        points,
      })
    );
  }

  // Legend sorted by AUC (lowest = most faithful)
  benchLegend.replaceChildren();
  const sorted = [...series].sort((a, b) => a.auc - b.auc);
  for (const s of sorted) {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const swatch = document.createElement('span');
    swatch.className = 'swatch';
    swatch.style.background = s.color;
    const txt = document.createElement('span');
    txt.textContent = `${s.name}: AUC ${s.auc.toFixed(3)}`;
    item.append(swatch, txt);
    benchLegend.appendChild(item);
  }
}

runFaithfulnessBtn.addEventListener('click', async () => {
  if (isRunning || !modelReady || !hasSourceImage || !currentAttnWeights || !baselineTop) return;
  isRunning = true;
  runFaithfulnessBtn.disabled = true;
  try {
    const layer = parseInt(layerSlider.value, 10);
    const head = parseInt(headSlider.value, 10);
    const targetIdx = baselineTop.index;
    const fractions = [0, 0.2, 0.4, 0.6, 0.8];

    const methods: Array<{ name: string; color: string; order: number[] }> = [
      {
        name: 'Single Head',
        color: '#a78bfa',
        order: rankPatchesDescending(extractSingleHeadCLS(currentAttnWeights, ATTN_CFG, layer, head)),
      },
      {
        name: 'Head Mean',
        color: '#38bdf8',
        order: rankPatchesDescending(computeHeadMeanCLS(currentAttnWeights, ATTN_CFG, layer)),
      },
      {
        name: 'Rollout',
        color: '#34d399',
        order: rankPatchesDescending(computeAttentionRollout(currentAttnWeights, ATTN_CFG, layer, 0.5)),
      },
      {
        name: 'Random',
        color: '#94a3b8',
        order: seededShuffle(C.numPatches, 1337),
      },
    ];

    const series: CurveSeries[] = [];
    for (const m of methods) {
      const probs: number[] = [baselineTop.probability];
      for (let i = 1; i < fractions.length; i++) {
        const k = Math.round(fractions[i] * C.numPatches);
        statusDiv.textContent = `Benchmarking ${m.name} (${Math.round(fractions[i] * 100)}% masked)...`;
        const norm = buildNormalizedFromPatches(m.order.slice(0, k));
        inference.uploadImage(norm);
        const { logits } = await inference.run();
        probs.push(softmaxProbAtIndex(logits, targetIdx));
      }
      series.push({
        name: m.name,
        color: m.color,
        probs,
        auc: computeDeletionAUC(fractions, probs),
      });
    }

    renderDeletionChart(fractions, series);
    const winner = [...series].sort((a, b) => a.auc - b.auc)[0];
    statusDiv.textContent = `Faithfulness complete · Most faithful: ${winner.name} (AUC ${winner.auc.toFixed(3)})`;
  } finally {
    isRunning = false;
    runFaithfulnessBtn.disabled = false;
  }
});

// --- File upload / Drag & drop ---
function handleFile(file: File) {
  if (!file.type.startsWith('image/')) return;
  const img = new Image();
  img.onload = () => {
    classifyNewImage(img);
    URL.revokeObjectURL(img.src);
  };
  img.src = URL.createObjectURL(file);
}

function triggerFilePicker() {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = 'image/*';
  input.onchange = () => {
    if (input.files?.length) handleFile(input.files[0]);
  };
  input.click();
}

uploadBtn.addEventListener('click', triggerFilePicker);

canvas.addEventListener('click', async (e) => {
  if (interactionMode === 'upload') {
    triggerFilePicker();
    return;
  }
  if (!hasSourceImage) return;
  const rect = canvas.getBoundingClientRect();
  const px = ((e.clientX - rect.left) / rect.width) * C.imgSize;
  const py = ((e.clientY - rect.top) / rect.height) * C.imgSize;

  if (interactionMode === 'patch') {
    const col = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor(px / C.patchSize)));
    const row = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor(py / C.patchSize)));
    selectedQueryToken = 1 + row * GRID_SIZE + col; // token 0 is CLS
    if (currentMode === 'rollout') {
      setMode('mean');
    } else {
      updateVisualization();
    }
    return;
  }

  // Mask mode
  const boxSize = C.patchSize * 2;
  const x = Math.max(0, Math.min(C.imgSize - boxSize, Math.round(px - boxSize / 2)));
  const y = Math.max(0, Math.min(C.imgSize - boxSize, Math.round(py - boxSize / 2)));
  occlusionMasks.push({ x, y, size: boxSize });
  await runInferenceOnCurrentSource(false);
});

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer?.files.length) handleFile(e.dataTransfer.files[0]);
});

// --- Sample image buttons ---
async function loadSampleImage(filename: string) {
  statusDiv.textContent = `Loading ${filename}...`;
  sampleImagesDiv.querySelectorAll('button').forEach((btn) => {
    btn.classList.toggle('active', btn.getAttribute('data-img') === filename);
  });

  try {
    const response = await fetch(`../../assets/img/vit-samples/${filename}`);
    if (!response.ok) throw new Error(`${response.status}`);
    const blob = await response.blob();
    const img = new Image();
    img.onload = () => {
      classifyNewImage(img);
      URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(blob);
  } catch (e) {
    statusDiv.textContent = `Failed to load ${filename}: ${e}`;
  }
}

sampleImagesDiv.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest('button');
  if (!btn) return;
  const imgFile = btn.getAttribute('data-img');
  if (imgFile) loadSampleImage(imgFile);
});

// Default to Rollout mode and load initial sample
setMode('rollout');
if (modelReady) {
  loadSampleImage('golden-retriever.jpg');
}
