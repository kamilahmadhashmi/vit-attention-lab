// Pure, XSS-safe SVG visualization components for ViT Attention Lab.
// All charts and gauges are driven strictly by live WebGPU inference data.

const SVG_NS = 'http://www.w3.org/2000/svg';

export function svgEl(tag: string, attrs: Record<string, string | number>): SVGElement {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

/**
 * Render a compact latency sparkline from real measured ms samples.
 */
export function renderLatencySparkline(svg: SVGSVGElement, samples: number[]) {
  svg.replaceChildren();
  const W = 96;
  const H = 28;
  const pad = 2;

  if (samples.length === 0) return;

  const min = Math.min(...samples);
  const max = Math.max(...samples);
  const span = Math.max(max - min, 1);

  const pts = samples.map((val, i) => {
    const x =
      samples.length === 1
        ? W / 2
        : pad + (i / (samples.length - 1)) * (W - pad * 2);
    const y = H - pad - ((val - min) / span) * (H - pad * 2);
    return { x, y };
  });

  if (pts.length === 1) {
    svg.appendChild(
      svgEl('circle', {
        cx: pts[0].x.toFixed(1),
        cy: pts[0].y.toFixed(1),
        r: 3,
        fill: '#38BDF8',
      })
    );
    return;
  }

  const linePath = pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(' ');

  const areaPath = `${linePath} L${pts[pts.length - 1].x.toFixed(1)},${H} L${pts[0].x.toFixed(1)},${H} Z`;

  svg.appendChild(
    svgEl('path', {
      d: areaPath,
      fill: 'rgba(56, 189, 248, 0.14)',
    })
  );
  svg.appendChild(
    svgEl('path', {
      d: linePath,
      fill: 'none',
      stroke: '#38BDF8',
      'stroke-width': 1.6,
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
    })
  );

  const last = pts[pts.length - 1];
  svg.appendChild(
    svgEl('circle', {
      cx: last.x.toFixed(1),
      cy: last.y.toFixed(1),
      r: 2.5,
      fill: '#EAF2FA',
      stroke: '#38BDF8',
      'stroke-width': 1.2,
    })
  );
}

/**
 * Render a radial gauge for normalized Shannon attention entropy [0, 1].
 */
export function renderEntropyGauge(svg: SVGSVGElement, entropy: number) {
  svg.replaceChildren();
  const size = 44;
  const cx = size / 2;
  const cy = size / 2;
  const r = 17;
  const circ = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(1, entropy));
  const color = clamped < 0.65 ? '#34D399' : clamped < 0.85 ? '#38BDF8' : '#A78BFA';

  svg.appendChild(
    svgEl('circle', {
      cx,
      cy,
      r,
      fill: 'none',
      stroke: 'rgba(148, 163, 184, 0.15)',
      'stroke-width': 4,
    })
  );

  const arc = svgEl('circle', {
    cx,
    cy,
    r,
    fill: 'none',
    stroke: color,
    'stroke-width': 4,
    'stroke-linecap': 'round',
    'stroke-dasharray': circ.toFixed(2),
    'stroke-dashoffset': (circ * (1 - clamped)).toFixed(2),
    transform: `rotate(-90 ${cx} ${cy})`,
  });
  arc.style.transition = 'stroke-dashoffset 0.35s cubic-bezier(0.22, 1, 0.36, 1), stroke 0.25s ease';
  svg.appendChild(arc);

  const txt = svgEl('text', {
    x: cx,
    y: cy + 3.5,
    'text-anchor': 'middle',
    fill: '#EAF2FA',
    'font-family': 'IBM Plex Mono, monospace',
    'font-size': '9.5',
    'font-weight': '500',
  });
  txt.textContent = clamped.toFixed(2);
  svg.appendChild(txt);
}

/**
 * Render INT8 disk vs. FP32 GPU horizontal memory comparison bars.
 */
export function renderMemoryBars(
  container: HTMLElement,
  diskBytes: number,
  gpuBytes: number
) {
  const maxBytes = Math.max(diskBytes, gpuBytes, 1);
  const diskMB = (diskBytes / (1024 * 1024)).toFixed(1);
  const gpuMB = (gpuBytes / (1024 * 1024)).toFixed(1);

  container.replaceChildren();

  const makeRow = (label: string, bytes: number, mb: string, fillClass: string) => {
    const row = document.createElement('div');
    row.className = 'mem-bar-row';
    const lbl = document.createElement('span');
    lbl.textContent = label;
    const track = document.createElement('div');
    track.className = 'mem-track';
    const fill = document.createElement('div');
    fill.className = fillClass;
    fill.style.width = `${Math.max(4, (bytes / maxBytes) * 100).toFixed(1)}%`;
    track.appendChild(fill);
    const val = document.createElement('span');
    val.style.textAlign = 'right';
    val.textContent = `${mb} MB`;
    row.append(lbl, track, val);
    return row;
  };

  container.append(
    makeRow('INT8', diskBytes, diskMB, 'mem-fill-int8'),
    makeRow('FP32', gpuBytes, gpuMB, 'mem-fill-fp32')
  );
}

export interface CurveSeries {
  name: string;
  color: string;
  probs: number[];
  auc: number;
}

/**
 * Render an interactive multi-series deletion curve faithfulness SVG chart
 * with progressive path drawing, hover crosshair, data points, and AUC legend.
 */
export function renderDeletionChart(
  svg: SVGSVGElement,
  legend: HTMLElement,
  tooltip: HTMLElement,
  emptyEl: HTMLElement,
  fractions: number[],
  series: CurveSeries[],
  animateDraw = true
) {
  svg.replaceChildren();
  legend.replaceChildren();

  if (series.length === 0) {
    emptyEl.style.display = 'grid';
    tooltip.classList.remove('visible');
    return;
  }
  emptyEl.style.display = 'none';

  const W = 540;
  const H = 165;
  const padL = 38;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxFrac = fractions[fractions.length - 1] || 0.8;

  // Horizontal gridlines & Y-axis labels
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const y = padT + (1 - frac) * plotH;
    svg.appendChild(
      svgEl('line', {
        x1: padL,
        y1: y,
        x2: padL + plotW,
        y2: y,
        stroke: 'rgba(148, 163, 184, 0.12)',
        'stroke-width': 1,
        'stroke-dasharray': frac === 0 || frac === 1 ? 'none' : '3 3',
      })
    );
    const label = svgEl('text', {
      x: padL - 6,
      y: y + 3,
      fill: '#5D6C7E',
      'font-family': 'IBM Plex Mono, monospace',
      'font-size': 9.5,
      'text-anchor': 'end',
    });
    label.textContent = `${Math.round(frac * 100)}%`;
    svg.appendChild(label);
  }

  // X-axis tick labels
  for (const f of fractions) {
    const x = padL + (f / maxFrac) * plotW;
    const label = svgEl('text', {
      x,
      y: H - 8,
      fill: '#8998AA',
      'font-family': 'IBM Plex Mono, monospace',
      'font-size': 9.5,
      'text-anchor': 'middle',
    });
    label.textContent = `${Math.round(f * 100)}%`;
    svg.appendChild(label);
  }

  // Series lines & data points
  for (const s of series) {
    const coords = s.probs.map((p, i) => ({
      x: padL + (fractions[i] / maxFrac) * plotW,
      y: padT + (1 - p) * plotH,
    }));

    const d = coords
      .map((pt, i) => `${i === 0 ? 'M' : 'L'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
      .join(' ');

    const path = svgEl('path', {
      d,
      fill: 'none',
      stroke: s.color,
      'stroke-width': 2.1,
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
    });
    if (animateDraw) path.classList.add('line-draw');
    svg.appendChild(path);

    for (const pt of coords) {
      svg.appendChild(
        svgEl('circle', {
          cx: pt.x.toFixed(1),
          cy: pt.y.toFixed(1),
          r: 3.1,
          fill: '#080B10',
          stroke: s.color,
          'stroke-width': 1.8,
        })
      );
    }
  }

  // Interactive hover crosshair
  const crosshair = svgEl('line', {
    x1: padL,
    y1: padT,
    x2: padL,
    y2: padT + plotH,
    stroke: 'rgba(234, 242, 250, 0.3)',
    'stroke-width': 1,
    'stroke-dasharray': '3 3',
    opacity: 0,
  });
  svg.appendChild(crosshair);

  const hitRect = svgEl('rect', {
    x: padL,
    y: padT,
    width: plotW,
    height: plotH,
    fill: 'transparent',
    style: 'cursor: crosshair',
  });

  hitRect.addEventListener('pointermove', (ev: Event) => {
    const pe = ev as PointerEvent;
    const rect = svg.getBoundingClientRect();
    const relX = ((pe.clientX - rect.left) / rect.width) * W;
    // Snap to closest measured fraction
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < fractions.length; i++) {
      const fx = padL + (fractions[i] / maxFrac) * plotW;
      const dist = Math.abs(relX - fx);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    const snapX = padL + (fractions[bestIdx] / maxFrac) * plotW;
    crosshair.setAttribute('x1', snapX.toFixed(1));
    crosshair.setAttribute('x2', snapX.toFixed(1));
    crosshair.setAttribute('opacity', '1');

    tooltip.replaceChildren();
    const title = document.createElement('div');
    title.style.color = '#8998AA';
    title.style.marginBottom = '3px';
    title.textContent = `${Math.round(fractions[bestIdx] * 100)}% masked`;
    tooltip.appendChild(title);

    for (const s of series) {
      if (bestIdx >= s.probs.length) continue;
      const row = document.createElement('div');
      row.style.color = s.color;
      row.textContent = `${s.name}: ${(s.probs[bestIdx] * 100).toFixed(1)}%`;
      tooltip.appendChild(row);
    }
    tooltip.classList.add('visible');
  });

  hitRect.addEventListener('pointerleave', () => {
    crosshair.setAttribute('opacity', '0');
    tooltip.classList.remove('visible');
  });

  svg.appendChild(hitRect);

  // Legend sorted by AUC ascending (lower deletion AUC = more faithful)
  const sorted = [...series].sort((a, b) => a.auc - b.auc);
  for (const s of sorted) {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const swatch = document.createElement('span');
    swatch.className = 'swatch';
    swatch.style.background = s.color;
    const txt = document.createElement('span');
    txt.textContent = `${s.name} · AUC ${s.auc.toFixed(3)}`;
    item.append(swatch, txt);
    legend.appendChild(item);
  }
}

/**
 * Render clickable 12-layer Entropy Filmstrip (L1..L12) from live GPU attention weights.
 * Clicking any bar jumps directly to that transformer layer.
 */
export function renderLayerEntropyStrip(
  container: HTMLElement,
  profile: number[],
  activeLayer: number,
  onSelectLayer: (layerIdx: number) => void
) {
  container.replaceChildren();
  profile.forEach((entropy, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = idx === activeLayer ? 'film-bar active' : 'film-bar';
    btn.title = `Layer ${idx + 1} · Entropy ${entropy.toFixed(2)}`;
    btn.setAttribute('aria-label', `Jump to layer ${idx + 1}, entropy ${entropy.toFixed(2)}`);

    const col = document.createElement('div');
    col.className = 'film-col';
    const fill = document.createElement('div');
    fill.className = 'film-fill';
    const hPct = Math.max(12, Math.min(100, entropy * 100));
    fill.style.height = `${hPct.toFixed(1)}%`;
    fill.style.background =
      entropy < 0.65
        ? '#34D399'
        : entropy < 0.85
        ? '#38BDF8'
        : '#A78BFA';
    col.appendChild(fill);

    const lbl = document.createElement('span');
    lbl.className = 'film-lbl';
    lbl.textContent = `${idx + 1}`;

    btn.append(col, lbl);
    btn.addEventListener('click', () => onSelectLayer(idx));
    container.appendChild(btn);
  });
}

/**
 * Smoothly animate a numeric text element honoring prefers-reduced-motion.
 */
export function animatePercentTransition(
  el: HTMLElement,
  target: number,
  decimals = 1,
  suffix = '%'
) {
  const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  if (reduced) {
    el.textContent = `${target.toFixed(decimals)}${suffix}`;
    return;
  }
  const current = parseFloat(el.textContent || '');
  const start = Number.isFinite(current) ? current : 0;
  const startTime = performance.now();
  const duration = 320;

  const step = (now: number) => {
    const t = Math.min(1, (now - startTime) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const val = start + (target - start) * eased;
    el.textContent = `${val.toFixed(decimals)}${suffix}`;
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
