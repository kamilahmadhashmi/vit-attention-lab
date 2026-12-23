// ViT Attention Lab — WebGPU Optical Bench Controller
//
// Upstream baseline: lyonsno/webgpu-vit-attention (BSD-3-Clause License).
// Extensions:
//   - Single Head, Head Mean, and O(L*N^2) Attention Rollout
//   - Clickable 12-Layer Entropy Filmstrip (L1..L12)
//   - Patch-to-Patch attention explorer with coordinate rulers & reticle HUD
//   - Causal patch occlusion ablation (Δpp warning)
//   - Progressive Deletion Curve Faithfulness AUC benchmark + interactive SVG chart
//   - Raycast-style Ctrl+K / Cmd+K Command Palette + Telemetry JSON export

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
  computeLayerEntropyProfile,
  findTopAttentionPatch,
  rankPatchesDescending,
  computeDeletionAUC,
  seededShuffle,
  summarizeLatencies,
} from './attentionAnalysis';
import {
  type CurveSeries,
  renderLatencySparkline,
  renderEntropyGauge,
  renderMemoryBars,
  renderDeletionChart,
  renderLayerEntropyStrip,
} from './uiComponents';
import {
  initSpotlightSurfaces,
  initMagneticButtons,
  playDecodeReveal,
} from './opticalFX';
import { CommandPalette, type PaletteCommand } from './commandPalette';

const C = DEIT_CONFIG;
const GRID_SIZE = C.imgSize / C.patchSize; // 14
const ATTN_CFG: AttentionConfig = {
  numLayers: C.numLayers,
  numHeads: C.numHeads,
  numTokens: C.numTokens,
  gridSize: GRID_SIZE,
};

// Build coordinate ruler ticks (0..13)
const rulerTop = document.querySelector('#rulerTop') as HTMLDivElement;
const rulerLeft = document.querySelector('#rulerLeft') as HTMLDivElement;
for (let i = 0; i < GRID_SIZE; i++) {
  const t = document.createElement('span');
  t.textContent = i % 2 === 0 ? String(i) : '·';
  rulerTop.appendChild(t);
  const l = document.createElement('span');
  l.textContent = i % 2 === 0 ? String(i) : '·';
  rulerLeft.appendChild(l);
}

// Initialize optical motion layer
playDecodeReveal(document.querySelector('#brandTitle'));
initSpotlightSurfaces();
initMagneticButtons();

// DOM references
const canvas = document.querySelector('#canvas') as HTMLCanvasElement;
const dropZone = document.querySelector('#dropZone') as HTMLDivElement;
const hoverHighlight = document.querySelector('#hoverHighlight') as HTMLDivElement;
const selectedHighlight = document.querySelector('#selectedHighlight') as HTMLDivElement;
const maskLayer = document.querySelector('#maskLayer') as HTMLDivElement;
const viewportHud = document.querySelector('#viewportHud') as HTMLDivElement;
const coordReadout = document.querySelector('#coordReadout') as HTMLSpanElement;
const headerDot = document.querySelector('#headerDot') as HTMLSpanElement;
const activePassBadge = document.querySelector('#activePassBadge') as HTMLSpanElement;
const cmdTriggerBtn = document.querySelector('#cmdTriggerBtn') as HTMLButtonElement;

const layerSlider = document.querySelector('#layerSlider') as HTMLInputElement;
const headSlider = document.querySelector('#headSlider') as HTMLInputElement;
const headRow = document.querySelector('#headRow') as HTMLDivElement;
const alphaSlider = document.querySelector('#alphaSlider') as HTMLInputElement;
const layerValue = document.querySelector('#layerValue') as HTMLSpanElement;
const headValue = document.querySelector('#headValue') as HTMLSpanElement;
const alphaValue = document.querySelector('#alphaValue') as HTMLSpanElement;

const modeButtons = document.querySelector('#modeButtons') as HTMLDivElement;
const segIndicator = document.querySelector('#segIndicator') as HTMLDivElement;
const layerFilmstrip = document.querySelector('#layerFilmstrip') as HTMLDivElement;

const patchInspectBtn = document.querySelector('#patchInspectBtn') as HTMLButtonElement;
const occludeToggleBtn = document.querySelector('#occludeToggleBtn') as HTMLButtonElement;
const occludePeakBtn = document.querySelector('#occludePeakBtn') as HTMLButtonElement;
const resetBtn = document.querySelector('#resetBtn') as HTMLButtonElement;
const uploadBtn = document.querySelector('#uploadBtn') as HTMLButtonElement;
const sampleImagesDiv = document.querySelector('#sampleImages') as HTMLDivElement;

const resultsDiv = document.querySelector('#results') as HTMLDivElement;
const ablationCard = document.querySelector('#ablationCard') as HTMLDivElement;
const ablationBadge = document.querySelector('#ablationBadge') as HTMLSpanElement;
const ablationDiv = document.querySelector('#ablationStatus') as HTMLDivElement;
const patchStatusDiv = document.querySelector('#patchStatus') as HTMLDivElement;
const statusDiv = document.querySelector('#status') as HTMLDivElement;

const metricLatencyLast = document.querySelector('#metricLatencyLast') as HTMLDivElement;
const metricLatencySub = document.querySelector('#metricLatencySub') as HTMLDivElement;
const latencySparkline = document.querySelector('#latencySparkline') as unknown as SVGSVGElement;
const metricEntropyVal = document.querySelector('#metricEntropyVal') as HTMLDivElement;
const metricEntropyClass = document.querySelector('#metricEntropyClass') as HTMLDivElement;
const entropyGauge = document.querySelector('#entropyGauge') as unknown as SVGSVGElement;
const memoryBars = document.querySelector('#memoryBars') as HTMLDivElement;
const metricRatio = document.querySelector('#metricRatio') as HTMLSpanElement;
const metricAdapter = document.querySelector('#metricAdapter') as HTMLDivElement;
const metricAvail = document.querySelector('#metricAvail') as HTMLDivElement;

const runFaithfulnessBtn = document.querySelector('#runFaithfulnessBtn') as HTMLButtonElement;
const cancelBenchBtn = document.querySelector('#cancelBenchBtn') as HTMLButtonElement;
const benchProgressTrack = document.querySelector('#benchProgressTrack') as HTMLDivElement;
const benchProgressFill = document.querySelector('#benchProgressFill') as HTMLDivElement;
const deletionChart = document.querySelector('#deletionChart') as unknown as SVGSVGElement;
const chartEmpty = document.querySelector('#chartEmpty') as HTMLDivElement;
const chartTooltip = document.querySelector('#chartTooltip') as HTMLDivElement;
const benchLegend = document.querySelector('#benchLegend') as HTMLDivElement;

function syncSliderFill(slider: HTMLInputElement) {
  const min = parseFloat(slider.min);
  const max = parseFloat(slider.max);
  const val = parseFloat(slider.value);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  slider.style.setProperty('--fill', `${pct.toFixed(1)}%`);
}
syncSliderFill(layerSlider);
syncSliderFill(headSlider);
syncSliderFill(alphaSlider);

// WebGPU initialization
const adapter = await navigator.gpu?.requestAdapter({
  featureLevel: 'compatibility',
});
quitIfAdapterNotAvailable(adapter);

const limits: Record<string, GPUSize32> = {};
quitIfLimitLessThan(adapter, 'maxComputeWorkgroupSizeX', 256, limits);
quitIfLimitLessThan(adapter, 'maxComputeInvocationsPerWorkgroup', 256, limits);
const device = await adapter.requestDevice({ requiredLimits: limits });
quitIfWebGPUNotAvailableOrMissingFeatures(adapter, device);

const adapterInfo = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
const adapterLabel = adapterInfo
  ? [adapterInfo.vendor, adapterInfo.architecture || adapterInfo.description]
      .filter(Boolean)
      .map((s) => String(s).toUpperCase())
      .join(' · ') || 'WebGPU Adapter'
  : 'WebGPU Adapter';
metricAdapter.textContent = adapterLabel;
metricAvail.textContent = adapterInfo?.description || 'Compute shader ready';

canvas.width = C.imgSize * 2;
canvas.height = C.imgSize * 2;

const context = canvas.getContext('webgpu')!;
const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format: presentationFormat });

const inference = new VitInference(device);
const visualizer = new AttentionVisualizer(device, context, presentationFormat);
visualizer.initialize();

// State
let labels: string[] = [];
let modelReady = false;
let currentAttnWeights: Float32Array | null = null;
let currentMode: AttentionMode = 'rollout';
let currentGrid: Float32Array | null = null;
let currentLayerProfile: number[] = [];
let lastBenchmarkSeries: CurveSeries[] = [];
let lastPredictions: Array<{ label: string; probability: number; index: number }> = [];
let interactionMode: 'upload' | 'mask' | 'patch' = 'upload';
let selectedQueryToken = 0;
let cancelBenchmarkRequested = false;
let diskBytes = 0;
let fp32Bytes = 0;

const sourceCanvas = document.createElement('canvas');
sourceCanvas.width = C.imgSize;
sourceCanvas.height = C.imgSize;
const sourceCtx = sourceCanvas.getContext('2d')!;
let hasSourceImage = false;

interface MaskBox {
  x: number;
  y: number;
  size: number;
}
let occlusionMasks: MaskBox[] = [];
let baselineTop: { label: string; probability: number; index: number } | null = null;
const latencySamples: number[] = [];

// Load weights & labels (no redundant HEAD request)
statusDiv.textContent = 'Loading quantized DeiT-Tiny weights (deit-tiny-int8.bin)…';
renderEntropyGauge(entropyGauge, 0);

try {
  const [weights, loadedLabels] = await Promise.all([
    loadWeights('../../assets/models/deit-tiny-int8.bin'),
    loadImageNetLabels('../../assets/models/imagenet-labels.json'),
  ]);
  labels = loadedLabels;
  diskBytes = weights.diskBytes;
  for (const t of weights.tensors.values()) fp32Bytes += t.data.byteLength;
  renderMemoryBars(memoryBars, diskBytes, fp32Bytes);
  metricRatio.textContent = `${(fp32Bytes / Math.max(diskBytes, 1)).toFixed(2)}×`;

  await inference.initialize(weights);
  modelReady = true;
  statusDiv.textContent = 'Ready · Local WebGPU inference initialized.';
} catch (e) {
  headerDot.classList.add('error');
  statusDiv.textContent = `Failed to load model: ${e instanceof Error ? e.message : String(e)}`;
  console.error(e);
}

function setBusyState(busy: boolean, label?: string) {
  dropZone.classList.toggle('inferring', busy);
  headerDot.classList.toggle('busy', busy);
  activePassBadge.textContent = label || (busy ? 'COMPUTING' : 'READY');
}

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

function renderMaskOutlines() {
  maskLayer.replaceChildren();
  for (const box of occlusionMasks) {
    const el = document.createElement('div');
    el.className = 'mask-box-outline';
    el.style.left = `${(box.x / C.imgSize) * 100}%`;
    el.style.top = `${(box.y / C.imgSize) * 100}%`;
    el.style.width = `${(box.size / C.imgSize) * 100}%`;
    el.style.height = `${(box.size / C.imgSize) * 100}%`;
    maskLayer.appendChild(el);
  }
}

function buildMaskedInput(): { normalized: Float32Array; rgba: Uint8ClampedArray } {
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = C.imgSize;
  tmpCanvas.height = C.imgSize;
  const ctx = tmpCanvas.getContext('2d')!;
  ctx.drawImage(sourceCanvas, 0, 0);

  if (occlusionMasks.length > 0) {
    ctx.fillStyle = 'rgb(124, 116, 104)';
    for (const box of occlusionMasks) ctx.fillRect(box.x, box.y, box.size, box.size);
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
  return { normalized, rgba };
}

function positionPatchBox(el: HTMLDivElement, row: number, col: number) {
  const cellPct = 100 / GRID_SIZE;
  el.style.left = `${col * cellPct}%`;
  el.style.top = `${row * cellPct}%`;
  el.style.width = `${cellPct}%`;
  el.style.height = `${cellPct}%`;
}

function jumpToLayer(layerIdx: number) {
  const clamped = Math.max(0, Math.min(C.numLayers - 1, layerIdx));
  layerSlider.value = String(clamped);
  layerValue.textContent = String(clamped + 1);
  syncSliderFill(layerSlider);
  updateVisualization();
}

function updateVisualization() {
  if (!currentAttnWeights) return;
  const layer = parseInt(layerSlider.value, 10);
  const head = parseInt(headSlider.value, 10);

  let grid: Float32Array;
  if (currentMode === 'head') {
    grid =
      selectedQueryToken === 0
        ? extractSingleHeadCLS(currentAttnWeights, ATTN_CFG, layer, head)
        : extractTokenAttention(currentAttnWeights, ATTN_CFG, layer, head, selectedQueryToken);
  } else if (currentMode === 'mean') {
    grid =
      selectedQueryToken === 0
        ? computeHeadMeanCLS(currentAttnWeights, ATTN_CFG, layer)
        : computeTokenHeadMean(currentAttnWeights, ATTN_CFG, layer, selectedQueryToken);
  } else {
    grid = computeAttentionRollout(currentAttnWeights, ATTN_CFG, layer, 0.5);
  }
  currentGrid = grid;

  // Update 12-layer entropy filmstrip from real GPU weights
  currentLayerProfile = computeLayerEntropyProfile(
    currentAttnWeights,
    ATTN_CFG,
    currentMode,
    head,
    selectedQueryToken
  );
  renderLayerEntropyStrip(layerFilmstrip, currentLayerProfile, layer, jumpToLayer);

  if (selectedQueryToken > 0 && currentMode !== 'rollout') {
    const pIdx = selectedQueryToken - 1;
    const pr = Math.floor(pIdx / GRID_SIZE);
    const pc = pIdx % GRID_SIZE;
    positionPatchBox(selectedHighlight, pr, pc);
    selectedHighlight.style.display = 'block';
    patchStatusDiv.textContent = `Query token: patch (${pr}, ${pc}) [tok #${selectedQueryToken}] → layer ${layer + 1} attention.`;
  } else {
    selectedHighlight.style.display = 'none';
    patchStatusDiv.textContent =
      currentMode === 'rollout'
        ? 'Query token: CLS (residual rollout propagated across layers 1→L).'
        : 'Query token: CLS (global). Press P for Patch Mode or M for Mask Mode.';
  }

  const entropy = computeAttentionEntropy(grid);
  const focusLabel = entropy < 0.65 ? 'Focused' : entropy < 0.85 ? 'Balanced' : 'Diffuse';
  metricEntropyVal.textContent = entropy.toFixed(2);
  metricEntropyClass.textContent = `${focusLabel}`;
  renderEntropyGauge(entropyGauge, entropy);

  const modeTag = currentMode === 'head' ? `HEAD ${head + 1}` : currentMode.toUpperCase();
  viewportHud.textContent = `L${layer + 1} · ${modeTag} · H ${entropy.toFixed(2)}`;

  visualizer.updateAttentionGrid(grid);
  visualizer.render();
}

function softmaxProbAtIndex(logits: Float32Array, targetIdx: number): number {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxLogit) maxLogit = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - maxLogit);
  return Math.exp(logits[targetIdx] - maxLogit) / sum;
}

function renderPredictions(
  predictions: Array<{ label: string; probability: number; index: number }>,
  logits: Float32Array
) {
  lastPredictions = predictions;
  resultsDiv.replaceChildren();
  predictions.forEach((p, rank) => {
    const pct = p.probability * 100;
    const row = document.createElement('div');
    row.className = rank === 0 ? 'pred-row top' : 'pred-row';

    const head = document.createElement('div');
    head.className = 'pred-head';
    const left = document.createElement('span');
    left.className = 'pred-left';
    const rankEl = document.createElement('span');
    rankEl.className = 'pred-rank';
    rankEl.textContent = `0${rank + 1}`;
    const labelEl = document.createElement('span');
    labelEl.className = 'pred-label';
    labelEl.textContent = p.label;
    left.append(rankEl, labelEl);

    const probEl = document.createElement('span');
    probEl.className = 'pred-prob';
    probEl.textContent = `${pct.toFixed(1)}%`;
    head.append(left, probEl);

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.min(100, Math.max(1.2, pct)).toFixed(1)}%`;
    track.appendChild(fill);

    row.append(head, track);
    resultsDiv.appendChild(row);
  });

  if (occlusionMasks.length === 0 || !baselineTop) {
    ablationCard.classList.remove('drop-warning');
    ablationBadge.textContent = 'Baseline';
    ablationDiv.textContent =
      'No patches occluded. Click "Occlude" or enable Mask Mode to measure causal Top-1 confidence drop.';
  } else {
    const baseProbNow = softmaxProbAtIndex(logits, baselineTop.index);
    const deltaPts = (baseProbNow - baselineTop.probability) * 100;
    const sign = deltaPts > 0 ? '+' : '';
    const isDrop = deltaPts < -5;
    ablationCard.classList.toggle('drop-warning', isDrop);
    ablationBadge.textContent = isDrop
      ? `${sign}${deltaPts.toFixed(1)} pp DROP`
      : `${sign}${deltaPts.toFixed(1)} pp`;
    ablationDiv.textContent =
      `${occlusionMasks.length} masked region${occlusionMasks.length > 1 ? 's' : ''} · ` +
      `"${baselineTop.label}" ${(baselineTop.probability * 100).toFixed(1)}% → ${(baseProbNow * 100).toFixed(1)}% ` +
      `(${sign}${deltaPts.toFixed(1)} pp vs. unoccluded baseline)`;
  }
}

let isRunning = false;
async function runInferenceOnCurrentSource(isBaseline: boolean) {
  if (isRunning || !modelReady || !hasSourceImage) return;
  isRunning = true;
  setBusyState(true, 'INFERENCE');
  try {
    renderMaskOutlines();
    const { normalized, rgba } = buildMaskedInput();
    visualizer.uploadImage(rgba, C.imgSize, C.imgSize);
    inference.uploadImage(normalized);

    const { logits, attnWeights, elapsedMs } = await inference.run();
    currentAttnWeights = attnWeights;

    latencySamples.push(elapsedMs);
    if (latencySamples.length > 24) latencySamples.shift();
    const stats = summarizeLatencies(latencySamples);
    metricLatencyLast.textContent = `${stats.lastMs.toFixed(0)} ms`;
    metricLatencySub.textContent = `med ${stats.medianMs.toFixed(0)} · min ${stats.minMs.toFixed(0)} ms`;
    renderLatencySparkline(latencySparkline, latencySamples);

    const predictions = topK(logits, labels, 5);
    if (isBaseline) baselineTop = predictions[0] ?? null;
    renderPredictions(predictions, logits);
    updateVisualization();

    statusDiv.textContent = `Pass complete in ${elapsedMs.toFixed(0)} ms · Layer ${parseInt(layerSlider.value, 10) + 1} · ${currentMode.toUpperCase()}`;
  } finally {
    isRunning = false;
    setBusyState(false, 'READY');
  }
}

async function classifyNewImage(img: HTMLImageElement | HTMLCanvasElement) {
  occlusionMasks = [];
  baselineTop = null;
  storeSourceImage(img);
  await runInferenceOnCurrentSource(true);
}

const MODE_INDEX: Record<AttentionMode, number> = { head: 0, mean: 1, rollout: 2 };
function setMode(mode: AttentionMode) {
  currentMode = mode;
  segIndicator.style.transform = `translateX(${MODE_INDEX[mode] * 100}%)`;
  modeButtons.querySelectorAll('button').forEach((btn) => {
    const active = btn.getAttribute('data-mode') === mode;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  headRow.classList.toggle('disabled', mode !== 'head');
  headSlider.disabled = mode !== 'head';
  updateVisualization();
}

modeButtons.addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest('button');
  if (!btn) return;
  const mode = btn.getAttribute('data-mode') as AttentionMode | null;
  if (mode) setMode(mode);
});

layerSlider.addEventListener('input', () => {
  syncSliderFill(layerSlider);
  layerValue.textContent = String(parseInt(layerSlider.value, 10) + 1);
  updateVisualization();
});

headSlider.addEventListener('input', () => {
  syncSliderFill(headSlider);
  headValue.textContent = String(parseInt(headSlider.value, 10) + 1);
  if (currentMode === 'head') updateVisualization();
});

alphaSlider.addEventListener('input', () => {
  syncSliderFill(alphaSlider);
  const alpha = parseInt(alphaSlider.value, 10);
  alphaValue.textContent = `${alpha}%`;
  visualizer.setOverlayAlpha(alpha / 100);
  if (currentAttnWeights) visualizer.render();
});

function setInteractionMode(mode: 'upload' | 'mask' | 'patch') {
  interactionMode = mode;
  patchInspectBtn.classList.toggle('active-purple', mode === 'patch');
  occludeToggleBtn.classList.toggle('active', mode === 'mask');
  dropZone.classList.toggle('show-grid', mode !== 'upload');
  canvas.style.cursor = mode === 'upload' ? 'pointer' : 'crosshair';
  if (mode === 'upload') {
    hoverHighlight.style.opacity = '0';
    coordReadout.textContent = '224×224 · 14×14 grid';
  }
}

patchInspectBtn.addEventListener('click', () => {
  const next = interactionMode === 'patch' ? 'upload' : 'patch';
  setInteractionMode(next);
  if (next === 'patch' && currentMode === 'rollout') setMode('mean');
});

occludeToggleBtn.addEventListener('click', () => {
  setInteractionMode(interactionMode === 'mask' ? 'upload' : 'mask');
});

occludePeakBtn.addEventListener('click', async () => {
  if (!currentGrid || !hasSourceImage) return;
  const peak = findTopAttentionPatch(currentGrid, GRID_SIZE);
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
  setInteractionMode('upload');
  await runInferenceOnCurrentSource(true);
});

canvas.addEventListener('pointermove', (e) => {
  if (interactionMode === 'upload') return;
  const rect = canvas.getBoundingClientRect();
  const px = ((e.clientX - rect.left) / rect.width) * C.imgSize;
  const py = ((e.clientY - rect.top) / rect.height) * C.imgSize;
  const col = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor(px / C.patchSize)));
  const row = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor(py / C.patchSize)));
  positionPatchBox(hoverHighlight, row, col);
  hoverHighlight.style.opacity = '1';
  coordReadout.textContent = `row ${row} · col ${col} · tok #${1 + row * GRID_SIZE + col}`;
});

canvas.addEventListener('pointerleave', () => {
  hoverHighlight.style.opacity = '0';
  if (interactionMode === 'upload') coordReadout.textContent = '224×224 · 14×14 grid';
});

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
    for (let c = 0; c < 3; c++) normalized[i * 3 + c] = (rgba[i * 4 + c] / 255.0 - mean[c]) / std[c];
  }
  return normalized;
}

cancelBenchBtn.addEventListener('click', () => {
  cancelBenchmarkRequested = true;
});

async function runFaithfulnessBenchmark() {
  if (isRunning || !modelReady || !hasSourceImage || !currentAttnWeights || !baselineTop) return;
  isRunning = true;
  cancelBenchmarkRequested = false;
  runFaithfulnessBtn.disabled = true;
  cancelBenchBtn.style.display = 'inline-flex';
  benchProgressTrack.classList.add('active');
  benchProgressFill.style.width = '0%';
  setBusyState(true, 'BENCHMARK');

  try {
    const layer = parseInt(layerSlider.value, 10);
    const head = parseInt(headSlider.value, 10);
    const targetIdx = baselineTop.index;
    const fractions = [0, 0.2, 0.4, 0.6, 0.8];

    const methods: Array<{ name: string; color: string; order: number[] }> = [
      {
        name: 'Single Head',
        color: '#A78BFA',
        order: rankPatchesDescending(extractSingleHeadCLS(currentAttnWeights, ATTN_CFG, layer, head)),
      },
      {
        name: 'Head Mean',
        color: '#38BDF8',
        order: rankPatchesDescending(computeHeadMeanCLS(currentAttnWeights, ATTN_CFG, layer)),
      },
      {
        name: 'Rollout',
        color: '#34D399',
        order: rankPatchesDescending(computeAttentionRollout(currentAttnWeights, ATTN_CFG, layer, 0.5)),
      },
      {
        name: 'Random',
        color: '#8C9AAB',
        order: seededShuffle(C.numPatches, 1337),
      },
    ];

    const totalPasses = methods.length * (fractions.length - 1);
    let completedPasses = 0;
    const series: CurveSeries[] = [];

    for (const m of methods) {
      if (cancelBenchmarkRequested) break;
      const probs: number[] = [baselineTop.probability];
      for (let i = 1; i < fractions.length; i++) {
        if (cancelBenchmarkRequested) break;
        const k = Math.round(fractions[i] * C.numPatches);
        statusDiv.textContent = `Benchmarking ${m.name} · ${Math.round(fractions[i] * 100)}% masked (${completedPasses + 1}/${totalPasses})…`;
        const norm = buildNormalizedFromPatches(m.order.slice(0, k));
        inference.uploadImage(norm);
        const { logits } = await inference.run();
        probs.push(softmaxProbAtIndex(logits, targetIdx));
        completedPasses++;
        benchProgressFill.style.width = `${(completedPasses / totalPasses) * 100}%`;
      }
      if (probs.length === fractions.length) {
        series.push({
          name: m.name,
          color: m.color,
          probs,
          auc: computeDeletionAUC(fractions, probs),
        });
        renderDeletionChart(deletionChart, benchLegend, chartTooltip, chartEmpty, fractions, series, true);
      }
    }

    lastBenchmarkSeries = series;
    if (cancelBenchmarkRequested) {
      statusDiv.textContent = `Benchmark canceled (${series.length}/${methods.length} methods completed).`;
    } else if (series.length > 0) {
      const winner = [...series].sort((a, b) => a.auc - b.auc)[0];
      statusDiv.textContent = `Faithfulness complete · Most faithful: ${winner.name} (AUC ${winner.auc.toFixed(3)})`;
    }
  } finally {
    isRunning = false;
    runFaithfulnessBtn.disabled = false;
    cancelBenchBtn.style.display = 'none';
    benchProgressTrack.classList.remove('active');
    setBusyState(false, 'READY');
  }
}

runFaithfulnessBtn.addEventListener('click', runFaithfulnessBenchmark);

// Export real session telemetry JSON
function exportTelemetryJSON() {
  const payload = {
    timestamp: new Date().toISOString(),
    adapter: adapterLabel,
    model: 'DeiT-Tiny (deit-tiny-int8.bin)',
    memoryBytes: { diskInt8: diskBytes, gpuFp32: fp32Bytes },
    latencyStatsMs: summarizeLatencies(latencySamples),
    activeMode: currentMode,
    activeLayer: parseInt(layerSlider.value, 10) + 1,
    layerEntropyProfile: currentLayerProfile,
    topPredictions: lastPredictions,
    faithfulnessAUC: lastBenchmarkSeries.map((s) => ({
      method: s.name,
      auc: Number(s.auc.toFixed(4)),
      probs: s.probs.map((p) => Number(p.toFixed(4))),
    })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'vit-attention-telemetry.json';
  a.click();
  URL.revokeObjectURL(a.href);
  statusDiv.textContent = 'Exported vit-attention-telemetry.json';
}

// File upload & Drag-drop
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
    selectedQueryToken = 1 + row * GRID_SIZE + col;
    if (currentMode === 'rollout') setMode('mean');
    else updateVisualization();
    return;
  }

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
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer?.files.length) handleFile(e.dataTransfer.files[0]);
});

async function loadSampleImage(filename: string) {
  statusDiv.textContent = `Loading ${filename}…`;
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

// Command Palette setup (Ctrl+K / Cmd+K)
const paletteCommands: PaletteCommand[] = [
  { id: 'mode-head', label: 'Switch to Single Head mode', group: 'Mode', shortcut: '1', run: () => setMode('head') },
  { id: 'mode-mean', label: 'Switch to Head Mean mode', group: 'Mode', shortcut: '2', run: () => setMode('mean') },
  { id: 'mode-rollout', label: 'Switch to Attention Rollout mode', group: 'Mode', shortcut: '3', run: () => setMode('rollout') },
  { id: 'act-patch', label: 'Toggle Patch Inspection Mode', group: 'Tool', shortcut: 'P', run: () => patchInspectBtn.click() },
  { id: 'act-mask', label: 'Toggle Mask Occlusion Mode', group: 'Tool', shortcut: 'M', run: () => occludeToggleBtn.click() },
  { id: 'act-occlude', label: 'Occlude Peak Attention Patch', group: 'Action', run: () => occludePeakBtn.click() },
  { id: 'act-bench', label: 'Run Faithfulness Benchmark (Deletion AUC)', group: 'Action', run: () => runFaithfulnessBenchmark() },
  { id: 'act-export', label: 'Export Telemetry & AUC as JSON', group: 'Action', run: exportTelemetryJSON },
  { id: 'act-reset', label: 'Reset Masks & Query Token', group: 'Action', shortcut: 'R', run: () => resetBtn.click() },
  { id: 'img-dog', label: 'Load Sample: Dog (Golden Retriever)', group: 'Sample', run: () => loadSampleImage('golden-retriever.jpg') },
  { id: 'img-cat', label: 'Load Sample: Cat (Tabby)', group: 'Sample', run: () => loadSampleImage('tabby-cat.jpg') },
  { id: 'img-parrot', label: 'Load Sample: Parrot (Macaw)', group: 'Sample', run: () => loadSampleImage('macaw.jpg') },
  { id: 'img-flower', label: 'Load Sample: Flower (Sunflower)', group: 'Sample', run: () => loadSampleImage('sunflower.jpg') },
  ...Array.from({ length: C.numLayers }, (_, i) => ({
    id: `layer-${i}`,
    label: `Jump to Layer ${i + 1}`,
    group: 'Layer',
    run: () => jumpToLayer(i),
  })),
];
const palette = new CommandPalette(paletteCommands);
cmdTriggerBtn.addEventListener('click', () => palette.open());

// Single-key shortcuts (ignored when typing in input)
window.addEventListener('keydown', (e) => {
  const tag = (e.target as HTMLElement)?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === '1') setMode('head');
  else if (k === '2') setMode('mean');
  else if (k === '3') setMode('rollout');
  else if (k === 'p') patchInspectBtn.click();
  else if (k === 'm') occludeToggleBtn.click();
  else if (k === 'r') resetBtn.click();
});

// Boot
setMode('rollout');
if (modelReady) {
  loadSampleImage('golden-retriever.jpg');
}
