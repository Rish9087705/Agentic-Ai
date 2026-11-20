// User preferences, persisted in localStorage (every access wrapped: storage may be blocked).
const KEY = "agentic-settings";

export const DEFAULTS = {
  theme: "system", // system | dark | light
  reduceMotion: false,
  fontSize: "m", // s | m | l
  topK: 5, // passages per question
  alwaysSources: false, // keep the sources panel open on desktop
  sidebarCollapsed: false,
};

export function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
    const legacyTheme = localStorage.getItem("agentic-theme");
    const s = { ...DEFAULTS, ...saved };
    if (!saved.theme && (legacyTheme === "light" || legacyTheme === "dark")) s.theme = legacyTheme;
    s.topK = Math.min(10, Math.max(3, Number(s.topK) || DEFAULTS.topK));
    return s;
  } catch {
    return { ...DEFAULTS };
  }
}

export function saveSettings(s) {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    /* storage blocked */
  }
}

export function resolveTheme(theme) {
  if (theme === "light" || theme === "dark") return theme;
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

/** Apply settings to <html> so CSS can react (theme, font size, motion). */
export function applySettings(s) {
  const root = document.documentElement;
  root.setAttribute("data-theme", resolveTheme(s.theme));
  root.setAttribute("data-font", s.fontSize || "m");
  const osReduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  root.setAttribute("data-motion", s.reduceMotion || osReduce ? "reduce" : "full");
}

/** "Llama-3.2-3B-Instruct-Q4_K_M.gguf | ctx=6144 | GPU (all layers)" -> "Llama 3.2 3B" */
export function humanModel(descriptionOrKey) {
  let n = (descriptionOrKey || "").split("|")[0].trim();
  if (!n) return "";
  n = n.replace(/^(ollama|openai):/i, "");
  n = n.replace(/\.gguf$/i, "");
  n = n.replace(/[-_.](I?Q\d[\w.]*|f16|bf16|fp16)$/i, "");
  n = n.replace(/^[A-Za-z]+_(?=[A-Za-z])/, ""); // "Qwen_Qwen3-4B" -> "Qwen3-4B"
  n = n.replace(/[-_]?instruct/i, "").replace(/[-_]?it$/i, "");
  n = n.replace(/^([a-z]+)([\d.]+)-(\d+(?:\.\d+)?)b$/i, (_, a, v, b) => `${a} ${v} ${b}B`); // catalog keys
  n = n.replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
  return n.replace(/^[a-z]/, (c) => c.toUpperCase());
}

export function humanGpu(name) {
  return (name || "").replace(/NVIDIA |GeForce |Laptop GPU|\(TM\)|\(R\)/g, "").replace(/\s+/g, " ").trim();
}

export function fmtBytes(n) {
  if (!Number.isFinite(n)) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  return `${(n / 1024 / 1024 / 1024).toFixed(2)} GB`;
}
