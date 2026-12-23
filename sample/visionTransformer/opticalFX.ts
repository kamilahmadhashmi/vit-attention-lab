// Lightweight GPU-composited micro-interaction & optical motion engine.
// Strictly respects `prefers-reduced-motion: reduce`.

export function prefersReducedMotion(): boolean {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
}

/**
 * Attach pointer-tracking spotlight CSS variables (--mx, --my) to all `.spot-surface`
 * elements for subtle Linear / Magic UI hairline illumination on hover.
 */
export function initSpotlightSurfaces() {
  if (prefersReducedMotion()) return;
  const surfaces = document.querySelectorAll<HTMLElement>('.spot-surface');
  surfaces.forEach((el) => {
    el.addEventListener('pointermove', (e) => {
      const rect = el.getBoundingClientRect();
      el.style.setProperty('--mx', `${(e.clientX - rect.left).toFixed(0)}px`);
      el.style.setProperty('--my', `${(e.clientY - rect.top).toFixed(0)}px`);
    });
  });
}

/**
 * Attach subtle magnetic pull to high-priority action buttons (`.magnetic`).
 * Uses pure GPU `transform` so zero layout thrashing occurs.
 */
export function initMagneticButtons() {
  if (prefersReducedMotion()) return;
  const buttons = document.querySelectorAll<HTMLElement>('.magnetic');
  buttons.forEach((btn) => {
    btn.addEventListener('pointermove', (e) => {
      const rect = btn.getBoundingClientRect();
      const dx = (e.clientX - (rect.left + rect.width / 2)) * 0.14;
      const dy = (e.clientY - (rect.top + rect.height / 2)) * 0.18;
      btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
    });
    btn.addEventListener('pointerleave', () => {
      btn.style.transform = '';
    });
  });
}

/**
 * Subtle technical character-decode boot reveal on a display heading.
 * Resolves to the exact original text within ~480ms.
 */
export function playDecodeReveal(el: HTMLElement | null) {
  if (!el || prefersReducedMotion()) return;
  const target = el.dataset.text || el.textContent || '';
  el.dataset.text = target;
  const glyphs = '01ABCDEF#%/-';
  const duration = 460;
  const start = performance.now();

  const tick = (now: number) => {
    const p = Math.min(1, (now - start) / duration);
    const revealed = Math.floor(p * target.length);
    let out = '';
    for (let i = 0; i < target.length; i++) {
      const ch = target[i];
      if (ch === ' ' || i < revealed) {
        out += ch;
      } else {
        out += glyphs[(i * 7 + Math.floor(now / 36)) % glyphs.length];
      }
    }
    el.textContent = out;
    if (p < 1) {
      requestAnimationFrame(tick);
    } else {
      el.textContent = target;
    }
  };
  requestAnimationFrame(tick);
}
