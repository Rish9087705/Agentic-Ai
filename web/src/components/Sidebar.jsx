import { useState } from "react";
import { fmtRelative } from "../api.js";
import { humanGpu, humanModel } from "../settings.js";
import Confirm from "./Confirm.jsx";
import SessionList from "./SessionList.jsx";
import SettingsPopover from "./SettingsPopover.jsx";

function modelState(info) {
  const llm = info?.llm || {};
  const plan = llm.plan || {};
  const dl = (info?.downloads || [])[0];
  const state = llm.state || (dl ? "downloading" : llm.loaded ? "loaded" : plan.downloaded ? "ready" : plan.model ? "not downloaded" : "");
  switch (state) {
    case "downloading": {
      const pct = dl ? ` ${Math.round(dl.pct || 0)}%` : "";
      const rate = dl?.rate_mb_s ? ` · ${Number(dl.rate_mb_s).toFixed(1)} MB/s` : "";
      return { tone: "warn", text: `Downloading${pct}${rate}` };
    }
    case "loaded":
      return { tone: "ok", text: "Loaded and ready" };
    case "ready":
      return { tone: "idle", text: "Downloaded · loads on first use" };
    case "not downloaded":
      return { tone: "warn", text: "Not downloaded yet · fetched on first use" };
    default:
      return { tone: "idle", text: "Status unknown" };
  }
}

function SystemCard({ info }) {
  if (!info) return <div className="card glass muted">Connecting to the local engine…</div>;
  const hw = info.hardware || {};
  const llm = info.llm || {};
  const plan = llm.plan || {};
  const store = info.store || {};
  const state = modelState(info);
  const modelName = llm.label || humanModel(llm.loaded ? llm.description : plan.model) || "—";
  const device = hw.gpu_name
    ? `GPU · ${humanGpu(hw.gpu_name)}${hw.vram_total_gb ? ` · ${hw.vram_total_gb} GB` : ""}`
    : `CPU · ${hw.cpu || "unknown"}`;
  return (
    <div className="card glass system">
      <div className="sys-line" title={hw.gpu_name || hw.cpu}>
        <span className="sys-icon" aria-hidden="true">
          ▣
        </span>
        <span className="sys-text">{device}</span>
      </div>
      <div className="sys-line model" title={plan.reason || llm.description || ""}>
        <span className={`dot ${state.tone}`} aria-hidden="true" />
        <span className="sys-model">
          <span className="sys-text">Model · {modelName}</span>
          <span className="sys-state">{state.text}</span>
        </span>
      </div>
      <div className="sys-line">
        <span className="sys-icon" aria-hidden="true">
          ≡
        </span>
        <span className="sys-text">
          Index · {store.documents ?? 0} document{store.documents === 1 ? "" : "s"} · {store.chunks ?? 0} chunks
        </span>
      </div>
      {(info.downloads || []).map((d) => (
        <div className="download-card" key={d.name}>
          <div className="small" title={d.name}>
            Downloading {humanModel(d.name) || d.name}
          </div>
          <div className="bar big" role="progressbar" aria-valuenow={Math.round(d.pct || 0)} aria-valuemin="0" aria-valuemax="100" aria-label={`${d.name} download`}>
            <span style={{ width: `${Math.min(100, d.pct || 0)}%` }} />
          </div>
          <div className="muted small">
            {d.done_mb} / {d.total_mb} MB · {Math.round(d.pct || 0)}%{d.rate_mb_s ? ` · ${Number(d.rate_mb_s).toFixed(1)} MB/s` : ""}
          </div>
        </div>
      ))}
      <details className="sys-details">
        <summary>Details</summary>
        <dl>
          <dt>CPU</dt>
          <dd>{hw.cpu}</dd>
          <dt>Memory</dt>
          <dd>
            {hw.ram_available_gb} of {hw.ram_total_gb} GB free
          </dd>
          {llm.loaded ? (
            <>
              <dt>Loaded as</dt>
              <dd>{llm.description}</dd>
            </>
          ) : (
            <>
              <dt>Plan</dt>
              <dd>
                {plan.model} · ctx {plan.ctx} · GPU layers {String(plan.gpu_layers)}
              </dd>
            </>
          )}
          <dt>Embeddings</dt>
          <dd>{info.embedding_model}</dd>
          <dt>Reranker</dt>
          <dd>{info.reranker || "off"}</dd>
          <dt>Search</dt>
          <dd>{store.search}</dd>
        </dl>
      </details>
    </div>
  );
}

export default function Sidebar({
  info,
  sources,
  summaries,
  sessions,
  activeSessionId,
  settings,
  onSettingsChange,
  onDeleteSource,
  onOpenSummary,
  onDeleteSummary,
  onNewChat,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
  onOpenPalette,
  collapsed,
  onToggleCollapse,
  open,
  onClose,
}) {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [confirmSource, setConfirmSource] = useState(null);
  const [confirmSummary, setConfirmSummary] = useState(null);

  if (collapsed) {
    return (
      <aside className="sidebar glass rail" aria-label="Sidebar (collapsed)">
        <button className="icon-btn" aria-label="Expand sidebar" title="Expand sidebar" onClick={onToggleCollapse}>
          »
        </button>
        <span className="logo" aria-hidden="true" />
        <button className="icon-btn" aria-label="New chat" title="New chat" onClick={onNewChat}>
          +
        </button>
        <button className="icon-btn" aria-label="Command palette" title="Commands (Ctrl/⌘ K)" onClick={onOpenPalette}>
          ⌘
        </button>
        <button className="icon-btn" aria-label="Settings" title="Settings" data-settings-toggle onClick={() => setSettingsOpen((o) => !o)}>
          ⚙
        </button>
        {settingsOpen && <SettingsPopover settings={settings} onChange={onSettingsChange} onClose={() => setSettingsOpen(false)} />}
      </aside>
    );
  }

  return (
    <aside className={`sidebar glass ${open ? "open" : ""}`}>
      <div className="sidebar-head">
        <h1>
          <span className="logo" aria-hidden="true" />
          Agentic AI
        </h1>
        <button className="icon-btn" aria-label="Settings" title="Settings" data-settings-toggle onClick={() => setSettingsOpen((o) => !o)}>
          ⚙
        </button>
        <button className="icon-btn desktop-only" aria-label="Collapse sidebar" title="Collapse sidebar" onClick={onToggleCollapse}>
          «
        </button>
        <button className="icon-btn mobile-only" aria-label="Close menu" onClick={onClose}>
          ×
        </button>
      </div>
      {settingsOpen && <SettingsPopover settings={settings} onChange={onSettingsChange} onClose={() => setSettingsOpen(false)} />}

      <h2>System</h2>
      <SystemCard info={info} />

      <SessionList
        sessions={sessions}
        activeId={activeSessionId}
        onNew={onNewChat}
        onSelect={onSelectSession}
        onRename={onRenameSession}
        onDelete={onDeleteSession}
      />

      <h2>Indexed sources</h2>
      {sources.length === 0 ? (
        <p className="muted hint">Nothing indexed yet. Add files in the Summarize tab.</p>
      ) : (
        <ul className="list">
          {sources.map((s) => (
            <li key={s.source}>
              {confirmSource === s.source ? (
                <Confirm
                  label="Remove from index?"
                  onYes={() => {
                    setConfirmSource(null);
                    onDeleteSource(s.source);
                  }}
                  onNo={() => setConfirmSource(null)}
                />
              ) : (
                <>
                  <div className="list-main">
                    <span className="name" title={s.source}>
                      {s.source}
                    </span>
                    <span className="muted small">
                      {s.chunks} chunks · {fmtRelative(s.indexed_at)}
                    </span>
                  </div>
                  <button className="icon-btn" aria-label={`Remove ${s.source} from index`} title="Remove from index" onClick={() => setConfirmSource(s.source)}>
                    ×
                  </button>
                </>
              )}
            </li>
          ))}
        </ul>
      )}

      <h2>Saved summaries</h2>
      {summaries.length === 0 ? (
        <p className="muted hint">No summaries saved yet.</p>
      ) : (
        <ul className="list">
          {summaries.map((s) => {
            const title = s.title || s.name;
            return (
              <li key={s.name}>
                {confirmSummary === s.name ? (
                  <Confirm
                    label="Delete summary?"
                    onYes={() => {
                      setConfirmSummary(null);
                      onDeleteSummary(s.name);
                    }}
                    onNo={() => setConfirmSummary(null)}
                  />
                ) : (
                  <>
                    <button className="link-btn list-main" onClick={() => onOpenSummary(s.name)} title={title}>
                      <span className="name">{title}</span>
                      <span className="muted small">
                        {fmtRelative(s.created_at)}
                        {s.words ? ` · ${Number(s.words).toLocaleString()} words` : ""}
                      </span>
                    </button>
                    <button className="icon-btn" aria-label={`Delete summary ${title}`} title="Delete" onClick={() => setConfirmSummary(s.name)}>
                      ×
                    </button>
                  </>
                )}
              </li>
            );
          })}
        </ul>
      )}

      <p className="muted small shortcuts">
        <kbd>⌘K</kbd> commands · <kbd>↵</kbd> send · <kbd>⇧↵</kbd> new line
      </p>
    </aside>
  );
}
