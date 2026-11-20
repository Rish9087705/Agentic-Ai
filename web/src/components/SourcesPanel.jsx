import { useEffect, useRef, useState } from "react";

const PREVIEW_CHARS = 320;

export default function SourcesPanel({ sources, activeN, onSelect, onViewPage, open, onClose }) {
  const refs = useRef({});
  const [expanded, setExpanded] = useState({});

  useEffect(() => {
    if (activeN != null) {
      refs.current[activeN]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
      setExpanded((e) => ({ ...e, [activeN]: true }));
    }
  }, [activeN]);

  useEffect(() => setExpanded({}), [sources]);

  return (
    <aside className={`sources-panel glass ${open ? "open" : ""}`} aria-label="Retrieved sources">
      <div className="section-head">
        <h2>Sources{sources?.length ? ` (${sources.length})` : ""}</h2>
        <button className="icon-btn mobile-only" aria-label="Close sources" onClick={onClose}>
          ×
        </button>
      </div>
      {!sources || sources.length === 0 ? (
        <p className="muted hint">The passages behind the latest answer appear here. Click a numbered badge in an answer to jump to its passage.</p>
      ) : (
        <ol className="passages">
          {sources.map((s) => {
            const long = (s.text || "").length > PREVIEW_CHARS;
            const isOpen = !!expanded[s.n];
            const text = long && !isOpen ? s.text.slice(0, PREVIEW_CHARS).trimEnd() + "…" : s.text;
            return (
              <li
                key={s.n}
                ref={(el) => (refs.current[s.n] = el)}
                className={`passage ${activeN === s.n ? "active" : ""}`}
                onClick={() => onSelect(s.n)}
                tabIndex={0}
                onKeyDown={(e) => e.key === "Enter" && onSelect(s.n)}
                aria-current={activeN === s.n ? "true" : undefined}
              >
                <div className="passage-title">
                  <span className="badge">{s.n}</span>
                  <span className="name" title={s.source}>
                    {s.source}
                  </span>
                </div>
                <div className="passage-meta">
                  <span className="muted small">
                    {s.page != null ? `${s.page_unit || "p."} ${s.page}` : "no page info"}
                    {typeof s.similarity === "number" ? ` · ${Math.round(s.similarity * 100)}% match` : ""}
                  </span>
                  {s.page != null && s.renderable && (
                    <button
                      className="btn small"
                      onClick={(e) => {
                        e.stopPropagation();
                        onViewPage(s);
                      }}
                    >
                      View page
                    </button>
                  )}
                </div>
                <p className="passage-text">{text}</p>
                {long && (
                  <button
                    className="link-btn small more"
                    onClick={(e) => {
                      e.stopPropagation();
                      setExpanded((x) => ({ ...x, [s.n]: !isOpen }));
                    }}
                    aria-expanded={isOpen}
                  >
                    {isOpen ? "Show less" : "Show more"}
                  </button>
                )}
              </li>
            );
          })}
        </ol>
      )}
    </aside>
  );
}
