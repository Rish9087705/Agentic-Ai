import { useEffect, useState } from "react";

const TIPS = [
  "Drop a PDF, a lecture recording, or a YouTube link…",
  "Ask follow-up questions — answers cite the exact page.",
  "Press Ctrl / ⌘ + K to open the command palette.",
  "Scanned PDFs and images are read with on-device OCR.",
  "Several files at once? You get one summary per file plus an overview.",
  "Everything runs locally. Nothing leaves this machine.",
];

export default function Hero({ title, subtitle, compact = false }) {
  const [i, setI] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setI((n) => (n + 1) % TIPS.length), 4500);
    return () => clearInterval(id);
  }, []);
  return (
    <div className={`hero ${compact ? "compact" : ""}`}>
      <div className="orbit" aria-hidden="true">
        <span className="core" />
        <span className="satellite s1" />
        <span className="satellite s2" />
        <span className="satellite s3" />
      </div>
      <h2 className="hero-title">{title}</h2>
      {subtitle && <p className="muted">{subtitle}</p>}
      <p className="tip" key={i} aria-live="polite">
        {TIPS[i]}
      </p>
    </div>
  );
}
