import { useEffect, useRef, useState } from "react";

const reduced = () =>
  typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Animates a number from 0 (or its previous value) to `target` in ~600ms. */
export function useCountUp(target, duration = 600) {
  const [value, setValue] = useState(target);
  const fromRef = useRef(0);
  useEffect(() => {
    if (typeof target !== "number" || Number.isNaN(target)) return;
    if (reduced()) {
      setValue(target);
      return;
    }
    const from = fromRef.current;
    const start = performance.now();
    let raf;
    const tick = (now) => {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      setValue(from + (target - from) * eased);
      if (p < 1) raf = requestAnimationFrame(tick);
      else fromRef.current = target;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, duration]);
  return value;
}

/** SVG progress ring for a 0..1 metric. */
export function Ring({ value, label, size = 84, stroke = 7, format }) {
  const v = Math.max(0, Math.min(1, Number(value) || 0));
  const shown = useCountUp(v);
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const text = format ? format(shown) : `${Math.round(shown * 100)}%`;
  return (
    <div className="ring" role="img" aria-label={`${label}: ${text}`}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <defs>
          <linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="var(--accent)" />
            <stop offset="1" stopColor="var(--accent-2)" />
          </linearGradient>
        </defs>
        <circle className="ring-track" cx={size / 2} cy={size / 2} r={r} strokeWidth={stroke} />
        <circle
          className="ring-fill"
          cx={size / 2}
          cy={size / 2}
          r={r}
          strokeWidth={stroke}
          stroke="url(#ringGrad)"
          strokeDasharray={c}
          strokeDashoffset={c * (1 - shown)}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
        />
      </svg>
      <span className="ring-value mono">{text}</span>
      <span className="ring-label">{label}</span>
    </div>
  );
}

/** Plain stat chip with a count-up number. */
export function Stat({ label, value, unit = "", digits = 1 }) {
  const n = typeof value === "number" ? value : null;
  const shown = useCountUp(n ?? 0);
  return (
    <span className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value mono">
        {n == null ? String(value) : Number.isInteger(n) ? Math.round(shown) : shown.toFixed(digits)}
        {unit}
      </span>
    </span>
  );
}

/** Inline SVG sparkline for a list of numbers. */
export function Sparkline({ points, width = 96, height = 24 }) {
  if (!points || points.length < 2) return <svg className="spark" width={width} height={height} aria-hidden="true" />;
  const max = Math.max(...points, 1);
  const min = Math.min(...points, 0);
  const span = max - min || 1;
  const step = width / (points.length - 1);
  const d = points.map((p, i) => `${(i * step).toFixed(1)},${(height - 2 - ((p - min) / span) * (height - 4)).toFixed(1)}`);
  return (
    <svg className="spark" width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <polyline points={d.join(" ")} fill="none" stroke="var(--accent)" strokeWidth="1.5" strokeLinejoin="round" />
      <circle cx={(points.length - 1) * step} cy={height - 2 - ((points[points.length - 1] - min) / span) * (height - 4)} r="2" fill="var(--accent)" />
    </svg>
  );
}
