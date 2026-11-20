export default function Toast({ message, kind = "error", onClose }) {
  if (!message) return null;
  return (
    <div className={`toast glass ${kind}`} role={kind === "error" ? "alert" : "status"}>
      <span>{message}</span>
      <button className="icon-btn" aria-label="Dismiss" onClick={onClose}>
        ×
      </button>
    </div>
  );
}
