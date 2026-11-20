import { useEffect, useState } from "react";
import { pageImageUrl } from "../api.js";

/** Modal showing a rendered document page with the cited text highlighted (server-side). */
export default function PageViewer({ target, onClose }) {
  const [state, setState] = useState("loading"); // loading | ok | error
  useEffect(() => {
    setState("loading");
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [target, onClose]);

  if (!target) return null;
  const { source, page, page_unit: unit, text } = target;
  const src = pageImageUrl(source, page, text);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal glass" role="dialog" aria-modal="true" aria-label={`${source}, page ${page}`} onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <strong>{source}</strong>
          <span className="muted">
            {unit || "p."} {page}
          </span>
          <a className="btn small" href={src} target="_blank" rel="noreferrer">
            Open
          </a>
          <button className="icon-btn" aria-label="Close" onClick={onClose}>
            ×
          </button>
        </div>
        <div className="modal-body">
          {state === "loading" && <div className="shimmer page-shimmer" aria-label="Loading page" />}
          {state === "error" ? (
            <p className="muted empty">Preview unavailable for this source.</p>
          ) : (
            <img
              src={src}
              alt={`Rendered page ${page} of ${source}`}
              className={state === "ok" ? "page-img in" : "page-img"}
              onLoad={() => setState("ok")}
              onError={() => setState("error")}
            />
          )}
        </div>
      </div>
    </div>
  );
}
