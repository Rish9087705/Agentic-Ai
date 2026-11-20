import { useEffect, useMemo, useRef, useState } from "react";

/**
 * Ctrl/Cmd+K palette. `actions`: [{id, label, hint?, group?, run}].
 */
export default function CommandPalette({ open, onClose, actions }) {
  const [q, setQ] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef(null);

  const filtered = useMemo(() => {
    const s = q.trim().toLowerCase();
    const list = s ? actions.filter((a) => (a.label + " " + (a.group || "")).toLowerCase().includes(s)) : actions;
    return list.slice(0, 40);
  }, [q, actions]);

  useEffect(() => {
    if (open) {
      setQ("");
      setCursor(0);
      setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  useEffect(() => setCursor(0), [q]);

  if (!open) return null;

  const run = (a) => {
    onClose();
    a.run();
  };

  return (
    <div className="palette-backdrop" onClick={onClose}>
      <div className="palette glass" role="dialog" aria-modal="true" aria-label="Command palette" onClick={(e) => e.stopPropagation()}>
        <input
          ref={inputRef}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Type a command…"
          aria-label="Search commands"
          onKeyDown={(e) => {
            if (e.key === "Escape") onClose();
            else if (e.key === "ArrowDown") {
              e.preventDefault();
              setCursor((c) => Math.min(filtered.length - 1, c + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setCursor((c) => Math.max(0, c - 1));
            } else if (e.key === "Enter" && filtered[cursor]) run(filtered[cursor]);
          }}
        />
        <ul role="listbox">
          {filtered.length === 0 && <li className="muted">No matching command</li>}
          {filtered.map((a, i) => (
            <li
              key={a.id}
              role="option"
              aria-selected={i === cursor}
              className={i === cursor ? "on" : ""}
              onMouseEnter={() => setCursor(i)}
              onClick={() => run(a)}
            >
              <span>
                {a.group && <span className="muted small">{a.group} · </span>}
                {a.label}
              </span>
              {a.hint && <kbd>{a.hint}</kbd>}
            </li>
          ))}
        </ul>
        <div className="palette-foot muted small">
          <kbd>↑</kbd>
          <kbd>↓</kbd> navigate · <kbd>↵</kbd> run · <kbd>esc</kbd> close
        </div>
      </div>
    </div>
  );
}
