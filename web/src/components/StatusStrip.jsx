import { humanGpu, humanModel } from "../settings.js";
import { Sparkline } from "./Rings.jsx";

/** Thin live strip under the top bar: device, model, tokens/s, active downloads. */
export default function StatusStrip({ info, series, busy }) {
  const hw = info?.hardware || {};
  const llm = info?.llm || {};
  const stats = info?.stats || {};
  const downloads = info?.downloads || [];
  const device = hw.gpu_name ? `GPU · ${humanGpu(hw.gpu_name)}` : "CPU";
  const name = llm.label || humanModel(llm.loaded ? llm.description : llm.plan?.model);
  const model = !name ? "—" : llm.loaded || llm.state === "loaded" ? name : `${name} · idle`;
  const tokS = stats.last_tok_s || stats.avg_tok_s;
  return (
    <div className="strip glass" aria-label="System status">
      <span className={`chip ${hw.gpu_name ? "gpu" : ""}`}>
        <span className="dot on" aria-hidden="true" /> {device}
      </span>
      <span className="chip" title={llm.plan?.reason || ""}>
        <span className={`dot ${llm.loaded ? "on" : busy ? "busy" : ""}`} aria-hidden="true" />
        {model}
      </span>
      <span className="chip mono" title="Generation speed (recent answers)">
        {tokS ? `${Number(tokS).toFixed(1)} tok/s` : "— tok/s"}
        <Sparkline points={series} />
      </span>
      {stats.generations > 0 && (
        <span className="chip muted small">
          {stats.questions || 0} Q · {stats.summaries || 0} summaries · {stats.cache_hits || 0} cache hits
        </span>
      )}
      {downloads.map((d) => (
        <span key={d.name} className="chip download" title={`${d.done_mb} / ${d.total_mb} MB`}>
          ⬇ {humanModel(d.name) || d.name}
          <span className="bar" aria-hidden="true">
            <span style={{ width: `${Math.min(100, d.pct || 0)}%` }} />
          </span>
          <span className="mono">
            {Math.round(d.pct || 0)}% {d.rate_mb_s ? `· ${Number(d.rate_mb_s).toFixed(1)} MB/s` : ""}
          </span>
        </span>
      ))}
    </div>
  );
}
