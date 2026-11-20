import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { ask, speak } from "../api.js";
import PageViewer from "./PageViewer.jsx";
import SourcesPanel from "./SourcesPanel.jsx";

// Citations like [1] or [2][3] become links to #cite-n, rendered as clickable badges.
const CITATION_RE = /\[(\d+)\](?!\()/g;
const toCitationLinks = (text) => text.replace(CITATION_RE, (_, n) => `[${n}](#cite-${n})`);

const STEP_TEXT = {
  searching: "Searching your documents…",
  reading: (n) => `Reading ${n} passage${n === 1 ? "" : "s"}…`,
  writing: "Writing answer…",
};

function AssistantMessage({ content, onCite, streaming }) {
  const components = {
    a: ({ href, children }) => {
      const m = /^#cite-(\d+)$/.exec(href || "");
      if (!m) {
        return (
          <a href={href} target="_blank" rel="noreferrer">
            {children}
          </a>
        );
      }
      const n = Number(m[1]);
      return (
        <button className="cite" onClick={() => onCite(n)} aria-label={`Show source ${n}`} title={`Show source ${n}`}>
          {n}
        </button>
      );
    },
  };
  return (
    <div className={`markdown ${streaming ? "streaming" : ""}`}>
      <ReactMarkdown components={components}>{toCitationLinks(content)}</ReactMarkdown>
      {streaming && <span className="caret" aria-hidden="true" />}
    </div>
  );
}

function exampleQuestions(sourceList) {
  const names = (sourceList || []).slice(0, 2).map((s) => s.source);
  if (!names.length) return [];
  const [a, b] = names;
  const qs = [`What is ${a} about?`, `Summarise the key points of ${a}`, `List the main numbers and dates in ${a}`];
  qs.push(b ? `What does ${b} say about its main topic?` : `What are the conclusions of ${a}?`);
  return qs;
}

/**
 * `session`: {id|null, messages:[{role, content, sources?}], filter?} — remount (key) when switching.
 * `onSessionAdopted(id)` when the server creates one; `onSessionsChanged()` to refresh the list.
 */
export default function ChatPanel({
  onError,
  onNotice,
  sourceList,
  session,
  topK,
  alwaysSources,
  onSessionAdopted,
  onSessionsChanged,
  onActivity,
  onGoSummarize,
  composerRef,
}) {
  const [messages, setMessages] = useState(session?.messages || []);
  const [sessionId, setSessionId] = useState(session?.id || null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState("searching");
  const [passageCount, setPassageCount] = useState(0);
  const [sources, setSources] = useState(() => {
    const last = [...(session?.messages || [])].reverse().find((m) => m.sources?.length);
    return last?.sources || [];
  });
  const [activeN, setActiveN] = useState(null);
  const [filter, setFilter] = useState(session?.filter || "");
  const [sheetOpen, setSheetOpen] = useState(false);
  const [viewing, setViewing] = useState(null);
  const [speakingIdx, setSpeakingIdx] = useState(null);
  const [ttsAvailable, setTtsAvailable] = useState(true);
  const controllerRef = useRef(null);
  const listRef = useRef(null);
  const localRef = useRef(null);
  const audioRef = useRef(null);
  const textareaRef = composerRef || localRef;

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  useEffect(() => onActivity?.(messages.length > 0), [messages.length, onActivity]);
  useEffect(() => () => controllerRef.current?.abort(), []);
  useEffect(() => {
    if (filter && !sourceList?.some((s) => s.source === filter)) setFilter("");
  }, [sourceList, filter]);

  const examples = useMemo(() => exampleQuestions(sourceList), [sourceList]);

  const historyFrom = (list) => {
    const history = [];
    for (let i = 0; i + 1 < list.length; i += 2) {
      if (list[i].role === "user" && list[i + 1].role === "assistant" && list[i + 1].content) {
        history.push({ question: list[i].content, answer: list[i + 1].content });
      }
    }
    return history;
  };

  /** Send `question`. With `replaceFrom`, messages from that index on are replaced (regenerate). */
  const send = (question, replaceFrom = null) => {
    question = (question || "").trim();
    if (!question || busy) return;
    const base = replaceFrom == null ? messages : messages.slice(0, replaceFrom);
    const history = historyFrom(base);
    setInput("");
    setBusy(true);
    setStep("searching");
    setPassageCount(0);
    setActiveN(null);
    setSources([]);
    setMessages([...base, { role: "user", content: question }, { role: "assistant", content: "" }]);

    const appendToLast = (fn) =>
      setMessages((m) => {
        const copy = m.slice();
        copy[copy.length - 1] = fn(copy[copy.length - 1]);
        return copy;
      });

    controllerRef.current = ask(
      { question, history, topK, source: filter || undefined, sessionId: sessionId || undefined },
      {
        sources: (list) => {
          setSources(list);
          setPassageCount(list.length);
          setStep("reading");
          appendToLast((last) => ({ ...last, sources: list }));
        },
        token: (d) => {
          setStep("writing");
          appendToLast((last) => ({ ...last, content: last.content + (d.text || "") }));
        },
        done: (d) => {
          appendToLast((last) => ({ ...last, content: d?.answer || last.content, elapsed: d?.elapsed_s, tokS: d?.tok_s }));
          setBusy(false);
          if (d?.session_id && d.session_id !== sessionId) {
            setSessionId(d.session_id);
            onSessionAdopted?.(d.session_id);
          }
          onSessionsChanged?.();
          textareaRef.current?.focus();
        },
        error: (d) => {
          onError(d.message || "The request failed.");
          appendToLast((last) => (last.content ? last : { ...last, content: "_No answer._" }));
          setBusy(false);
        },
      }
    );
  };

  const stop = () => {
    controllerRef.current?.abort();
    setBusy(false);
    setMessages((m) => {
      const copy = m.slice();
      const last = copy[copy.length - 1];
      if (last?.role === "assistant" && !last.content) copy[copy.length - 1] = { ...last, content: "_Stopped._" };
      return copy;
    });
  };

  const showSourcesFor = (msg, n) => {
    if (msg.sources) setSources(msg.sources);
    setActiveN(n);
    setSheetOpen(true);
  };

  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      onNotice?.("Copied.");
    } catch {
      onError("Clipboard is not available.");
    }
  };

  const readAloud = async (text, idx) => {
    setSpeakingIdx(idx);
    try {
      const blob = await speak(text);
      if (!blob) {
        setTtsAvailable(false);
        onError("Text-to-speech is not available on this server.");
        return;
      }
      if (audioRef.current) {
        audioRef.current.src = URL.createObjectURL(blob);
        await audioRef.current.play();
      }
    } catch (e) {
      onError(e.message);
    } finally {
      setSpeakingIdx(null);
    }
  };

  const editQuestion = (text) => {
    setInput(text);
    textareaRef.current?.focus();
  };

  const stepText = step === "reading" ? STEP_TEXT.reading(passageCount) : STEP_TEXT[step];
  const lastIdx = messages.length - 1;

  return (
    <section className={`panel chat ${alwaysSources ? "pin-sources" : ""}`}>
      <div className="chat-main">
        <div className="messages" ref={listRef}>
          <div className="thread" aria-live="polite" aria-busy={busy}>
            {messages.length === 0 && (
              <div className="empty-chat">
                <h2 className="hero-title">Ask your documents</h2>
                {examples.length ? (
                  <>
                    <p className="muted">Answers cite the page they came from. Try one of these, or type your own question.</p>
                    <ul className="examples">
                      {examples.map((q) => (
                        <li key={q}>
                          <button className="example" onClick={() => send(q)}>
                            {q}
                          </button>
                        </li>
                      ))}
                    </ul>
                  </>
                ) : (
                  <>
                    <p className="muted">Nothing is indexed yet. Add a document first, then come back and ask about it.</p>
                    <button className="btn primary" onClick={onGoSummarize}>
                      Add documents
                    </button>
                  </>
                )}
              </div>
            )}
            {messages.map((m, i) => (
              <div key={i} className={`msg ${m.role} in`}>
                {m.role === "user" ? (
                  <>
                    <p>{m.content}</p>
                    {!busy && (
                      <div className="msg-actions" aria-label="Message actions">
                        <button className="btn small ghost" onClick={() => editQuestion(m.content)} title="Put this question back in the box">
                          Edit
                        </button>
                      </div>
                    )}
                  </>
                ) : m.content ? (
                  <>
                    <AssistantMessage content={m.content} streaming={busy && i === lastIdx} onCite={(n) => showSourcesFor(m, n)} />
                    {busy && i === lastIdx && (
                      <span className="muted small step" role="status">
                        {stepText}
                      </span>
                    )}
                    {!(busy && i === lastIdx) && (
                      <div className="msg-foot">
                        {m.elapsed != null && (
                          <span className="muted small">
                            {m.elapsed.toFixed(1)} s{m.tokS ? ` · ${Number(m.tokS).toFixed(0)} tok/s` : ""}
                            {m.sources?.length ? ` · ${m.sources.length} sources` : ""}
                          </span>
                        )}
                        <div className="msg-actions" aria-label="Answer actions">
                          <button className="btn small ghost" onClick={() => copyText(m.content)}>
                            Copy
                          </button>
                          {!busy && i > 0 && messages[i - 1].role === "user" && (
                            <button className="btn small ghost" onClick={() => send(messages[i - 1].content, i - 1)} title="Ask the same question again">
                              Regenerate
                            </button>
                          )}
                          {ttsAvailable && (
                            <button className="btn small ghost" onClick={() => readAloud(m.content, i)} disabled={speakingIdx != null}>
                              {speakingIdx === i ? "Preparing…" : "Read aloud"}
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="thinking">
                    <span className="orb" aria-hidden="true" />
                    <span className="muted" role="status">
                      {stepText}
                    </span>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
        <audio ref={audioRef} controls className="audio" />

        <div className="composer glass">
          {sourceList?.length > 0 && (
            <label className="filter">
              <span className="muted small">Search in</span>
              <select value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Limit the search to one source" title={filter || "All sources"}>
                <option value="">All sources</option>
                {sourceList.map((s) => (
                  <option key={s.source} value={s.source}>
                    {s.source}
                  </option>
                ))}
              </select>
            </label>
          )}
          <textarea
            ref={textareaRef}
            rows={2}
            placeholder="Ask a question… (Enter to send, Shift+Enter for a new line)"
            aria-label="Your question"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
          />
          <button className="btn mobile-only" onClick={() => setSheetOpen(true)} aria-label="Show sources">
            Sources{sources.length ? ` (${sources.length})` : ""}
          </button>
          {busy ? (
            <button className="btn danger" onClick={stop}>
              ■ Stop
            </button>
          ) : (
            <button className="btn primary" onClick={() => send(input)} disabled={!input.trim()} title={input.trim() ? "Send (Enter)" : "Type a question first"}>
              Send
            </button>
          )}
        </div>
      </div>

      {sheetOpen && <div className="backdrop mobile-only" onClick={() => setSheetOpen(false)} />}
      <SourcesPanel sources={sources} activeN={activeN} onSelect={setActiveN} onViewPage={setViewing} open={sheetOpen} onClose={() => setSheetOpen(false)} />
      {viewing && <PageViewer target={viewing} onClose={() => setViewing(null)} />}
    </section>
  );
}
