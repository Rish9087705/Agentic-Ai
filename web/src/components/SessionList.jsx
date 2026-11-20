import { useState } from "react";
import { fmtRelative } from "../api.js";
import Confirm from "./Confirm.jsx";

export default function SessionList({ sessions, activeId, onNew, onSelect, onRename, onDelete }) {
  const [editing, setEditing] = useState(null);
  const [draft, setDraft] = useState("");
  const [confirming, setConfirming] = useState(null);

  const startEdit = (s) => {
    setEditing(s.id);
    setDraft(s.title || "");
  };
  const commit = (id) => {
    const t = draft.trim();
    setEditing(null);
    if (t) onRename(id, t);
  };

  return (
    <>
      <div className="section-head">
        <h2>Chats</h2>
        <button className="btn small" onClick={onNew}>
          + New chat
        </button>
      </div>
      {sessions.length === 0 ? (
        <p className="muted hint">No chats yet. Ask a question in the Chat tab.</p>
      ) : (
        <ul className="list">
          {sessions.map((s) => (
            <li key={s.id} className={s.id === activeId ? "active" : ""} aria-current={s.id === activeId ? "true" : undefined}>
              {editing === s.id ? (
                <input
                  className="inline-edit"
                  autoFocus
                  value={draft}
                  aria-label="Chat title"
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={() => commit(s.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") commit(s.id);
                    if (e.key === "Escape") setEditing(null);
                  }}
                />
              ) : confirming === s.id ? (
                <Confirm
                  label="Delete chat?"
                  onYes={() => {
                    setConfirming(null);
                    onDelete(s.id);
                  }}
                  onNo={() => setConfirming(null)}
                />
              ) : (
                <>
                  <button
                    className="link-btn list-main"
                    onClick={() => onSelect(s.id)}
                    onDoubleClick={() => startEdit(s)}
                    title={`${s.title || "Untitled chat"} — double-click to rename`}
                  >
                    <span className="name">{s.title || "Untitled chat"}</span>
                    <span className="muted small">
                      {fmtRelative(s.updated_at || s.created_at)} · {s.messages ?? 0} msg{(s.messages ?? 0) === 1 ? "" : "s"}
                    </span>
                  </button>
                  <button className="icon-btn" aria-label={`Rename chat ${s.title || ""}`} title="Rename" onClick={() => startEdit(s)}>
                    ✎
                  </button>
                  <button className="icon-btn" aria-label={`Delete chat ${s.title || ""}`} title="Delete" onClick={() => setConfirming(s.id)}>
                    ×
                  </button>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
