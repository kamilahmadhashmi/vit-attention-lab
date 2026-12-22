# ViT Attention Lab · WebGPU Compute

Interactive **Vision Transformer (`DeiT-Tiny`, ImageNet-1000)** inference and interpretability lab running **100% client-side in WebGPU compute shaders (WGSL)** — zero backend, zero Python at runtime, zero API keys.

**Live Demo (GitHub Pages):** `https://kamilahmadhashmi.github.io/vit-attention-lab/`

---

## Features & Original Extensions

Built on top of the open-source WebGPU DeiT-Tiny engine from [`lyonsno/webgpu-vit-attention`](https://github.com/lyonsno/webgpu-vit-attention) (BSD-3-Clause), this project adds:

1. **Multi-Mode Attention Attribution (`sample/visionTransformer/attentionAnalysis.ts`)**
   - **Single Head:** raw `CLS → patch` attention for any `(layer, head)` pair.
   - **Head Mean:** average attention across all 3 heads at the selected layer.
   - **Attention Rollout** (Abnar & Zuidema, 2020): residual-aware propagation from layer `0` through layer `L` implemented via backward `CLS`-row propagation — **`O(L · N²)`** instead of naive **`O(L · N³)`** full matrix products (verified mathematically to `< 1e-5` against naive rollout in unit tests).
2. **Normalized Shannon Entropy Readout**
   - Quantifies how focused (`→ 0.00`) vs. diffuse (`→ 1.00`) the active attention map is across all 196 spatial patches.
3. **Interactive Causal Patch Occlusion Ablation**
   - Toggle **Click to Mask** to occlude any `32×32` patch with ImageNet mean gray (`rgb(124, 116, 104)`), or click **Occlude Peak** to automatically mask the highest-attention region.
   - Re-runs full DeiT-Tiny WebGPU inference and reports the exact **Top-1 probability drop (`Δpp`)** vs. the unoccluded baseline.
4. **Live Compute Telemetry & Responsive Research UI**
   - Reports inference latency (`last / median / min` ms), dequantized weight footprint (`5.8 MB INT8 → 21.8 MB FP32`), WebGPU adapter info, and proportional Top-5 prediction confidence bars.
5. **Cross-Platform Build Fix & Automated Tests**
   - Fixed Windows Rollup invocation in `build/tools/build.js` (`node node_modules/rollup/dist/bin/rollup`).
   - Added 6 deterministic Node unit tests (`tests/attentionAnalysis.test.mjs`) and GitHub Pages CI/CD (`.github/workflows/pages.yml`).

---

## Verified Local Benchmark (AMD Ryzen 7 8840HS · Radeon 780M)

| Metric | Observed Value |
|---|---|
| GPU Adapter | `amd · rdna-3` (WebGPU compute, no fallback) |
| Model Footprint | `5.8 MB` INT8 disk → `21.8 MB` FP32 GPU buffers |
| Cold First Inference | `548 ms` (Layer 12 · Rollout) |
| Dog Sample Top-1 | `golden retriever` (`81.3%`) |
| Unit Tests | `6 / 6 PASS` (`node --test`) |

---

## Architecture

```text
224×224 RGB Image (Upload / Drag-Drop / Sample / Masked Occlusion)
  └─ ImageNet Normalization
       └─ patchEmbed.wgsl    → 14×14 patches (16×16) + CLS token + pos_embed (197 × 192)
            └─ 12× Transformer Blocks (Pre-LN, WebGPU compute shaders)
                 ├─ layerNorm.wgsl → attnScores.wgsl → attnSoftmax.wgsl → attnApply.wgsl → Proj + Residual
                 └─ layerNorm.wgsl → mlp.wgsl (192 → 768 tanh-GELU → 192) + Residual
            └─ Final LayerNorm + Linear Head (CLS token) → 1,000 ImageNet logits
                 ├─ attentionAnalysis.ts → Single Head | Head Mean | O(L·N²) Rollout | Entropy
                 └─ visualize.wgsl       → Bilinear viridis heatmap overlay
```

---

## Quick Start

Requires **Node.js 20+** and a **WebGPU-capable browser** (Chrome / Edge).

```bash
npm install
npm test
npm run build
npx servez --no-unity-hack -p 8080 out
```

Open `http://localhost:8080/sample/visionTransformer/`.

*(Optional: `tools/convert_deit_weights.py` can regenerate `public/assets/models/deit-tiny-int8.bin` from `timm` if you want to experiment with another DeiT-Tiny checkpoint; the quantized 5.8 MB binary is already included.)*

---

## Roadmap
- [ ] **On-GPU INT8 dequantization** inside `mlp.wgsl` (cut GPU weight memory from `21.8 MB` → `~5.8 MB`)
- [ ] **Shared-memory tiled matmul** (`var<workgroup>`) + WebGPU `timestamp-query` profiling
- [ ] **Deletion Curve Faithfulness AUC** comparing Single Head vs. Head Mean vs. Rollout
- [ ] **Patch-to-Patch attention explorer** (hover/click any of the 196 patches)

---

## License & Attribution

- Licensed under the **BSD 3-Clause License** — see [`LICENSE`](./LICENSE) and [`sample/visionTransformer/THIRD_PARTY_NOTICES.md`](./sample/visionTransformer/THIRD_PARTY_NOTICES.md).
- Upstream WebGPU DeiT-Tiny inference engine, custom `DEIT` v2 binary format, and WGSL shaders: **Copyright (c) 2026, Noah Lyons** ([`lyonsno/webgpu-vit-attention`](https://github.com/lyonsno/webgpu-vit-attention)).
- Extensions & deployment: **Kamil Ahmad Hashmi** ([`kamilahmadhashmi/vit-attention-lab`](https://github.com/kamilahmadhashmi/vit-attention-lab)).
