import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  deleteSession,
  deleteSource,
  deleteSummary,
  getInfo,
  getSession,
  getSessions,
  getSources,
  getStats,
  getSummaries,
  getSummary,
  renameSession,
} from "./api.js";
import ChatPanel from "./components/ChatPanel.jsx";
import CommandPalette from "./components/CommandPalette.jsx";
import Sidebar from "./components/Sidebar.jsx";
import StatusStrip from "./components/StatusStrip.jsx";
import SummarizePanel from "./components/SummarizePanel.jsx";
import Toast from "./components/Toast.jsx";
import { applySettings, loadSettings, resolveTheme, saveSettings } from "./settings.js";

const TABS = ["summarize", "chat"];

function tabFromUrl() {
  try {
    const t = new URLSearchParams(window.location.search).get("tab");
    return TABS.includes(t) ? t : "summarize";
  } catch {
    return "summarize";
  }
}

export default function App() {
  const [tab, setTab] = useState(tabFromUrl);
  const [settings, setSettings] = useState(loadSettings);
  const [info, setInfo] = useState(null);
  const [series, setSeries] = useState([]);
  const [sources, setSources] = useState([]);
  const [summaries, setSummaries] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [chat, setChat] = useState({ key: 0, id: null, messages: [], filter: "" });
  const [chatActive, setChatActive] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [opened, setOpened] = useState(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const composerRef = useRef(null);
  const dropRef = useRef(null);

  // ---- url <-> tab ----------------------------------------------------------------
  useEffect(() => {
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.get("tab") !== tab) {
        url.searchParams.set("tab", tab);
        window.history.replaceState(null, "", url);
      }
    } catch {
      /* ignore */
    }
  }, [tab]);
  useEffect(() => {
    const onPop = () => setTab(tabFromUrl());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // ---- settings ---------------------------------------------------------------
  useEffect(() => {
    applySettings(settings);
    saveSettings(settings);
  }, [settings]);
  useEffect(() => {
    // follow the OS when the theme is "system"
    const mq = window.matchMedia?.("(prefers-color-scheme: light)");
    const onChange = () => settings.theme === "system" && applySettings(settings);
    mq?.addEventListener?.("change", onChange);
    return () => mq?.removeEventListener?.("change", onChange);
  }, [settings]);
  const theme = resolveTheme(settings.theme);
  const toggleTheme = () => setSettings((s) => ({ ...s, theme: theme === "dark" ? "light" : "dark" }));
  const toggleCollapse = () => setSettings((s) => ({ ...s, sidebarCollapsed: !s.sidebarCollapsed }));

  // ---- data -------------------------------------------------------------------
  const refreshSessions = useCallback(() => getSessions().then(setSessions).catch(() => {}), []);
  const refreshStats = useCallback(
    () =>
      getStats()
        .then((s) => setSeries((s.recent || []).slice(-30).map((p) => Number(p.tok_s) || 0)))
        .catch(() => {}),
    []
  );

  const refresh = useCallback(async () => {
    const results = await Promise.allSettled([getInfo(), getSources(), getSummaries()]);
    const [i, s, m] = results;
    if (i.status === "fulfilled") setInfo(i.value);
    if (s.status === "fulfilled") setSources(s.value);
    if (m.status === "fulfilled") setSummaries(m.value);
    const failed = results.find((r) => r.status === "rejected");
    if (failed) setError(`Could not reach the server: ${failed.reason.message}`);
    refreshSessions();
    refreshStats();
  }, [refreshSessions, refreshStats]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // Poll /api/info: fast while a download is running, slow otherwise.
  const downloading = (info?.downloads || []).length > 0;
  useEffect(() => {
    const id = setInterval(() => getInfo().then(setInfo).catch(() => {}), downloading ? 3000 : 15000);
    return () => clearInterval(id);
  }, [downloading]);

  useEffect(() => {
    if (notice) {
      const id = setTimeout(() => setNotice(""), 3500);
      return () => clearTimeout(id);
    }
  }, [notice]);

  // ---- sessions ---------------------------------------------------------------
  const openChat = useCallback((patch) => {
    setChat((c) => ({ key: c.key + 1, id: null, messages: [], filter: "", ...patch }));
    setTab("chat");
    setMenuOpen(false);
    setTimeout(() => composerRef.current?.focus(), 50);
  }, []);
  const newChat = useCallback(() => openChat({}), [openChat]);

  const selectSession = useCallback(async (id) => {
    try {
      const s = await getSession(id);
      setChat((c) => ({ key: c.key + 1, id: s.id, messages: s.messages || [], filter: "" }));
      setTab("chat");
      setMenuOpen(false);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  const onRenameSession = async (id, title) => {
    try {
      await renameSession(id, title);
      refreshSessions();
    } catch (e) {
      setError(e.message);
    }
  };

  const onDeleteSession = async (id) => {
    try {
      await deleteSession(id);
      if (chat.id === id) setChat((c) => ({ key: c.key + 1, id: null, messages: [], filter: "" }));
      refreshSessions();
      setNotice("Chat deleted.");
    } catch (e) {
      setError(e.message);
    }
  };

  // ---- sources / summaries ---------------------------------------------------
  const onDeleteSource = async (source) => {
    try {
      await deleteSource(source);
      setNotice(`Removed ${source} from the index.`);
      await refresh();
    } catch (e) {
      setError(e.message);
    }
  };

  const onOpenSummary = useCallback(async (name) => {
    try {
      const s = await getSummary(name);
      const meta = (summaries || []).find((x) => x.name === name);
      setOpened({ ...s, title: meta?.title });
      setTab("summarize");
      setMenuOpen(false);
    } catch (e) {
      setError(e.message);
    }
  }, [summaries]);

  const onDeleteSummary = async (name) => {
    try {
      await deleteSummary(name);
      setSummaries((list) => list.filter((s) => s.name !== name));
      setNotice("Summary deleted.");
    } catch (e) {
      setError(e.message);
    }
  };

  // ---- keyboard ------------------------------------------------------------------
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
        setMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const actions = useMemo(
    () => [
      { id: "summarize", group: "Go", label: "Summarize files or a link", hint: "1", run: () => { setTab("summarize"); setTimeout(() => dropRef.current?.focus(), 50); } },
      { id: "chat", group: "Go", label: "Chat with documents", hint: "2", run: () => { setTab("chat"); setTimeout(() => composerRef.current?.focus(), 50); } },
      { id: "new-chat", group: "Chat", label: "New chat", run: newChat },
      { id: "theme", group: "View", label: `Switch to ${theme === "dark" ? "light" : "dark"} theme`, run: toggleTheme },
      { id: "sidebar", group: "View", label: settings.sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar", run: toggleCollapse },
      { id: "refresh", group: "View", label: "Refresh system info", run: refresh },
      ...sessions.slice(0, 10).map((s) => ({ id: `s-${s.id}`, group: "Open chat", label: s.title || "Untitled chat", run: () => selectSession(s.id) })),
      ...summaries.slice(0, 15).map((s) => ({ id: `m-${s.name}`, group: "Open summary", label: s.title || s.name, run: () => onOpenSummary(s.name) })),
    ],
    [theme, settings.sidebarCollapsed, sessions, summaries, newChat, selectSession, onOpenSummary, refresh] // eslint-disable-line react-hooks/exhaustive-deps
  );

  const calm = tab === "chat" && chatActive; // no ambient motion while reading answers

  return (
    <div className={`app ${settings.sidebarCollapsed ? "collapsed" : ""} ${calm ? "calm" : ""}`}>
      <div className="aurora" aria-hidden="true" />
      <Sidebar
        info={info}
        sources={sources}
        summaries={summaries}
        sessions={sessions}
        activeSessionId={chat.id}
        settings={settings}
        onSettingsChange={setSettings}
        onDeleteSource={onDeleteSource}
        onOpenSummary={onOpenSummary}
        onDeleteSummary={onDeleteSummary}
        onNewChat={newChat}
        onSelectSession={selectSession}
        onRenameSession={onRenameSession}
        onDeleteSession={onDeleteSession}
        onOpenPalette={() => setPaletteOpen(true)}
        collapsed={settings.sidebarCollapsed && !menuOpen}
        onToggleCollapse={toggleCollapse}
        open={menuOpen}
        onClose={() => setMenuOpen(false)}
      />
      {menuOpen && <div className="backdrop" onClick={() => setMenuOpen(false)} />}

      <main className="main">
        <header className="topbar">
          <button className="icon-btn mobile-only" aria-label="Open menu" onClick={() => setMenuOpen(true)}>
            ☰
          </button>
          <nav className="tabs glass" role="tablist" aria-label="Main">
            <button role="tab" aria-selected={tab === "summarize"} className={tab === "summarize" ? "on" : ""} onClick={() => setTab("summarize")}>
              Summarize
            </button>
            <button role="tab" aria-selected={tab === "chat"} className={tab === "chat" ? "on" : ""} onClick={() => setTab("chat")}>
              Chat
            </button>
          </nav>
          <button className="btn small desktop-only palette-btn" onClick={() => setPaletteOpen(true)}>
            Commands <kbd>⌘K</kbd>
          </button>
        </header>
        <StatusStrip info={info} series={series} busy={false} />

        <div className="content" hidden={tab !== "summarize"}>
          <SummarizePanel
            onError={setError}
            onNotice={setNotice}
            onJobDone={() => refresh()}
            onAskAbout={(source) => openChat({ filter: source || "" })}
            opened={opened}
            clearOpened={() => setOpened(null)}
            dropRef={dropRef}
          />
        </div>
        <div className="content" hidden={tab !== "chat"}>
          <ChatPanel
            key={chat.key}
            session={chat}
            topK={settings.topK}
            alwaysSources={settings.alwaysSources}
            onError={setError}
            onNotice={setNotice}
            sourceList={sources}
            composerRef={composerRef}
            onActivity={setChatActive}
            onGoSummarize={() => setTab("summarize")}
            onSessionAdopted={(id) => setChat((c) => ({ ...c, id }))}
            onSessionsChanged={() => {
              refreshSessions();
              refreshStats();
              getInfo().then(setInfo).catch(() => {});
            }}
          />
        </div>
      </main>

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} actions={actions} />
      <Toast message={error} kind="error" onClose={() => setError("")} />
      <Toast message={notice} kind="ok" onClose={() => setNotice("")} />
    </div>
  );
}
