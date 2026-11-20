import { useEffect, useRef } from "react";

/** Inline "Delete? Yes / No" that replaces a row's actions; never a window.confirm. */
export default function Confirm({ label = "Delete?", onYes, onNo }) {
  const yesRef = useRef(null);
  useEffect(() => {
    yesRef.current?.focus();
    const onKey = (e) => e.key === "Escape" && onNo();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onNo]);
  return (
    <span className="confirm" role="group" aria-label={label}>
      <span className="confirm-label">{label}</span>
      <button ref={yesRef} className="btn small danger" onClick={onYes}>
        Yes
      </button>
      <button className="btn small" onClick={onNo}>
        No
      </button>
    </span>
  );
}
