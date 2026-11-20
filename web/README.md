# Agentic AI — web UI

React 18 + Vite, plain JSX, hand-written CSS. The FastAPI backend serves the built `dist/` folder at `/`.

```bash
npm install
npm run dev      # http://localhost:5173, /api proxied to http://127.0.0.1:8000 (start `python main.py serve` first)
npm run build    # -> dist/ (picked up automatically by the server)
```

Layout: `src/api.js` (fetch + SSE helpers), `src/App.jsx` (state, theme, command palette, sessions),
`src/components/` — `Sidebar`, `SessionList`, `StatusStrip`, `SummarizePanel`, `ChatPanel`, `SourcesPanel`,
`PageViewer`, `CommandPalette`, `Hero`, `Rings` (progress rings, count-up, sparkline), `Toast`.

Theme: dark by default (animated aurora, glass panels), light via the ☀/☾ toggle (persisted in `localStorage`).
All decorative motion is disabled under `prefers-reduced-motion`. Keyboard: `Ctrl/⌘ K` command palette,
`Enter` send, `Shift+Enter` newline, `Esc` close dialogs.

## Usability notes (v3.2)

- Fully offline: no external fonts, scripts or images; system font stacks only.
- Settings (gear in the sidebar): theme (system/dark/light), text size, passages per question, reduce motion, always show sources. Stored in `localStorage` under `agentic-settings`.
- Sidebar collapses to a rail (`«` button, remembered); at ≤900 px it becomes a drawer and the sources panel a bottom sheet.
- Chat: answers are capped at ~820 px for readability; hover a message for Copy / Regenerate / Read aloud (assistant) or Edit (user); destructive actions confirm inline.
