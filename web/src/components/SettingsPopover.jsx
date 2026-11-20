import { useEffect, useRef } from "react";

function Segmented({ label, value, options, onChange }) {
  return (
    <div className="setting">
      <span className="setting-label">{label}</span>
      <div className="segmented" role="radiogroup" aria-label={label}>
        {options.map(([v, text]) => (
          <button key={v} role="radio" aria-checked={value === v} className={value === v ? "on" : ""} onClick={() => onChange(v)}>
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

/** Preferences card anchored under the sidebar's gear button. */
export default function SettingsPopover({ settings, onChange, onClose }) {
  const ref = useRef(null);
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    const onClick = (e) => {
      if (ref.current && !ref.current.contains(e.target) && !e.target.closest?.("[data-settings-toggle]")) onClose();
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onClick);
    ref.current?.querySelector("button, input")?.focus();
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onClick);
    };
  }, [onClose]);

  const set = (patch) => onChange({ ...settings, ...patch });

  return (
    <div ref={ref} className="settings glass" role="dialog" aria-label="Settings">
      <div className="section-head">
        <strong>Settings</strong>
        <button className="icon-btn" aria-label="Close settings" onClick={onClose}>
          ×
        </button>
      </div>
      <Segmented
        label="Theme"
        value={settings.theme}
        onChange={(theme) => set({ theme })}
        options={[
          ["system", "System"],
          ["dark", "Dark"],
          ["light", "Light"],
        ]}
      />
      <Segmented
        label="Text size"
        value={settings.fontSize}
        onChange={(fontSize) => set({ fontSize })}
        options={[
          ["s", "S"],
          ["m", "M"],
          ["l", "L"],
        ]}
      />
      <label className="setting">
        <span className="setting-label">
          Passages per question <span className="mono">{settings.topK}</span>
        </span>
        <input type="range" min="3" max="10" step="1" value={settings.topK} onChange={(e) => set({ topK: Number(e.target.value) })} />
        <span className="muted small">More passages = fuller answers, slower.</span>
      </label>
      <label className="setting check">
        <input type="checkbox" checked={settings.reduceMotion} onChange={(e) => set({ reduceMotion: e.target.checked })} />
        <span>Reduce motion</span>
      </label>
      <label className="setting check">
        <input type="checkbox" checked={settings.alwaysSources} onChange={(e) => set({ alwaysSources: e.target.checked })} />
        <span>Always show the sources panel</span>
      </label>
    </div>
  );
}
