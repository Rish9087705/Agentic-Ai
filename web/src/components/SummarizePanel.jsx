import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { speak, startFilesJob, startUrlJob, startYoutubeJob, summaryDownloadUrl, watchJob } from "../api.js";
import { fmtBytes } from "../settings.js";
import Hero from "./Hero.jsx";
import { Ring, Stat } from "./Rings.jsx";

const STAGES = ["loading", "indexing", "summarizing", "evaluating", "done"];
const STAGE_LABEL = {
  loading: "Loading input",
  indexing: "Indexing",
  summarizing: "Summarizing",
  evaluating: "Evaluating",
  done: "Done",
};
const ACCEPT = ".pdf,.docx,.pptx,.xlsx,.epub,.html,.htm,.md,.txt,.csv,.json,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp,.mp3,.wav,.m4a,.flac,.ogg,.mp4,.mkv,.webm";

function StageTrack({ stage }) {
  const idx = Math.max(0, STAGES.indexOf(stage));
  return (
    <ol className="stages" aria-hidden="true">
      {STAGES.map((s, i) => (
        <li key={s} className={i < idx ? "done" : i === idx ? "now" : ""}>
          {STAGE_LABEL[s]}
        </li>
      ))}
    </ol>
  );
}

export default function SummarizePanel({ onError, onNotice, onJobDone, onAskAbout, opened, clearOpened, dropRef }) {
  const [files, setFiles] = useState([]);
  const [youtube, setYoutube] = useState("");
  const [url, setUrl] = useState("");
  const [mode, setMode] = useState("summarize");
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState(null);
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [ttsAvailable, setTtsAvailable] = useState(true);
  const [speaking, setSpeaking] = useState(false);
  const [title, setTitle] = useState("");
  const [flash, setFlash] = useState(false);
  const closeRef = useRef(null);
  const audioRef = useRef(null);
  const fileInput = useRef(null);

  // A saved summary opened from the sidebar replaces the current view.
  useEffect(() => {
    if (opened) {
      setTitle(opened.title || opened.name);
      setText(opened.markdown);
      setResult({ name: opened.name, saved: true, documents: [] });
      setStatus(null);
      clearOpened();
    }
  }, [opened, clearOpened]);

  useEffect(() => () => closeRef.current?.(), []);

  const addFiles = (list) => {
    const incoming = Array.from(list || []);
    setFiles((prev) => {
      const seen = new Set(prev.map((f) => f.name + f.size));
      return [...prev, ...incoming.filter((f) => !seen.has(f.name + f.size))];
    });
  };

  const hasYoutube = youtube.trim() !== "";
  const hasUrl = url.trim() !== "";
  const hasInput = files.length > 0 || hasYoutube || hasUrl;
  const reason = running ? "Working…" : !hasInput ? "Add a file or paste a link to start" : "";

  const run = async () => {
    if (!hasInput || running) return;
    setRunning(true);
    setStatus({ stage: "loading", message: "Starting…" });
    setText("");
    setResult(null);
    setTitle("");
    try {
      let job;
      if (files.length) {
        job = await startFilesJob(files, mode);
        setTitle(files.length === 1 ? files[0].name : `${files.length} files`);
      } else if (hasYoutube) {
        job = await startYoutubeJob(youtube.trim(), mode);
        setTitle(youtube.trim());
      } else {
        job = await startUrlJob(url.trim(), mode);
        setTitle(url.trim());
      }
      closeRef.current = watchJob(job.job_id, {
        status: (d) => setStatus(d),
        token: (d) => setText((t) => t + (d.text || "")),
        summary: (d) => {
          setResult({ ...d, mode });
          if (d.text) setText(d.text);
        },
        error: (d) => {
          onError(d.message || "The job failed.");
          setRunning(false);
          setStatus(null);
        },
        done: () => {
          setRunning(false);
          setStatus((s) => (s ? { ...s, stage: "done", message: "Finished" } : s));
          setFlash(true);
          setTimeout(() => setFlash(false), 700);
          onNotice?.(mode === "index" ? "Indexed. Ask about it in Chat." : "Summary ready.");
          setFiles([]);
          setYoutube("");
          setUrl("");
          onJobDone();
        },
      });
    } catch (e) {
      onError(e.message);
      setRunning(false);
      setStatus(null);
    }
  };

  const readAloud = async () => {
    if (!text) return;
    setSpeaking(true);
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
      setSpeaking(false);
    }
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      onNotice?.("Copied to clipboard.");
    } catch {
      onError("Clipboard is not available.");
    }
  };

  const metrics = result?.metrics || {};
  const timings = result?.timings || {};
  const otherMetrics = Object.entries(metrics).filter(([k]) => !["semantic_similarity", "coverage"].includes(k));
  const isIndexResult = result && result.mode === "index";
  const askSource = result?.documents?.length === 1 ? result.documents[0].source : "";
  const canAsk = result && !result.saved && (result.documents?.length > 0 || isIndexResult);

  return (
    <section className={`panel summarize ${flash ? "flash" : ""}`}>
      <div className="inputs glass">
        <div
          ref={dropRef}
          className={`dropzone ${dragging ? "drag" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            addFiles(e.dataTransfer.files);
          }}
          onClick={() => fileInput.current?.click()}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), fileInput.current?.click())}
          role="button"
          tabIndex={0}
          aria-label="Add files to summarize or index"
        >
          <input
            ref={fileInput}
            type="file"
            multiple
            hidden
            accept={ACCEPT}
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <span className="drop-icon" aria-hidden="true">
            ⬡
          </span>
          <strong>Drag &amp; drop files here</strong>
          <div className="drop-actions">
            <button
              className="btn primary"
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                fileInput.current?.click();
              }}
            >
              Browse files
            </button>
          </div>
          <div className="muted small formats">
            PDF, Word, PowerPoint, Excel, EPUB, web pages, text and Markdown · images and scanned PDFs are read with OCR · audio and video are transcribed
          </div>
        </div>

        {files.length > 0 && (
          <ul className="filelist" aria-label="Selected files">
            {files.map((f) => (
              <li key={f.name + f.size}>
                <span className="name" title={f.name}>
                  {f.name}
                </span>
                <span className="muted small">{fmtBytes(f.size)}</span>
                <button className="icon-btn" aria-label={`Remove ${f.name}`} title="Remove" onClick={() => setFiles((prev) => prev.filter((x) => x !== f))}>
                  ×
                </button>
              </li>
            ))}
            <li className="muted small total">
              {files.length} file{files.length === 1 ? "" : "s"} · {fmtBytes(files.reduce((n, f) => n + f.size, 0))}
            </li>
          </ul>
        )}

        <div className="fields">
          <label className="field">
            <span>…or a YouTube link</span>
            <input type="url" placeholder="https://www.youtube.com/watch?v=…" value={youtube} onChange={(e) => setYoutube(e.target.value)} />
          </label>
          <label className="field">
            <span>…or a web page / online PDF</span>
            <input type="url" placeholder="https://example.com/article" value={url} onChange={(e) => setUrl(e.target.value)} />
          </label>
        </div>

        <div className="actions">
          <div className="mode">
            <div className="segmented" role="radiogroup" aria-label="What to do">
              <button role="radio" aria-checked={mode === "summarize"} className={mode === "summarize" ? "on" : ""} onClick={() => setMode("summarize")}>
                Summarize
              </button>
              <button role="radio" aria-checked={mode === "index"} className={mode === "index" ? "on" : ""} onClick={() => setMode("index")}>
                Index only
              </button>
            </div>
            <span className="muted small">{mode === "summarize" ? "Writes a summary and makes the text searchable in Chat." : "Makes the text searchable in Chat without writing a summary (faster)."}</span>
          </div>
          <div className="run">
            {reason && !running && (
              <span className="muted small" id="run-reason">
                {reason}
              </span>
            )}
            <button className="btn primary big" onClick={run} disabled={!hasInput || running} aria-describedby={reason ? "run-reason" : undefined}>
              {running ? (
                <>
                  <span className="orb tiny" aria-hidden="true" /> Working…
                </>
              ) : mode === "index" ? (
                "Index"
              ) : (
                "Summarize"
              )}
            </button>
          </div>
        </div>
      </div>

      {status && (
        <div className={`status glass ${status.stage === "done" ? "done" : ""}`} role="status" aria-live="polite">
          <StageTrack stage={status.stage} />
          <div className="status-line">
            {running && <span className="orb tiny" aria-hidden="true" />}
            <strong>{STAGE_LABEL[status.stage] || status.stage}</strong>
            {status.message && <span className="muted"> — {status.message}</span>}
          </div>
        </div>
      )}

      {!status && !text && !result && <Hero title="Summarize anything" subtitle="Documents, recordings, web pages and videos — summarized and indexed on this machine. Nothing leaves your computer." />}

      {(text || result) && (
        <article className="output glass in">
          <div className="output-head">
            <h2 title={title}>{title || "Summary"}</h2>
            <div className="output-actions">
              {text && (
                <button className="btn small" onClick={copy}>
                  Copy
                </button>
              )}
              {result?.name &&
                ["md", "json", "html"].map((fmt) => (
                  <a key={fmt} className="btn small" href={summaryDownloadUrl(result.name, fmt)} download title={`Download as .${fmt}`}>
                    .{fmt}
                  </a>
                ))}
              {text && ttsAvailable && (
                <button className="btn small" onClick={readAloud} disabled={speaking || running}>
                  {speaking ? "Preparing audio…" : "Read aloud"}
                </button>
              )}
              {canAsk && !running && (
                <button className="btn small primary" onClick={() => onAskAbout?.(askSource)}>
                  Ask questions about this →
                </button>
              )}
            </div>
          </div>
          <audio ref={audioRef} controls className="audio" />

          {isIndexResult ? (
            <div className="index-result">
              <p className="muted">Indexed for chat — {result.metrics?.chunks ?? 0} chunks in total.</p>
              <table className="table">
                <thead>
                  <tr>
                    <th>Source</th>
                    <th>Words</th>
                    <th>Chunks</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {(result.documents || []).map((d) => (
                    <tr key={d.source}>
                      <td className="name" title={d.source}>
                        {d.source}
                      </td>
                      <td className="mono">{d.words?.toLocaleString?.() ?? d.words ?? ""}</td>
                      <td className="mono">{d.chunks}</td>
                      <td>{d.cached ? "already indexed" : "new"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className={`markdown reading ${running ? "streaming" : ""}`}>
              <ReactMarkdown>{text}</ReactMarkdown>
              {running && text && <span className="caret" aria-hidden="true" />}
            </div>
          )}

          {result?.cached && <p className="muted small">Served from cache — same document and model as before.</p>}

          {result?.metrics && !isIndexResult && (
            <div className="metrics" aria-label="Quality metrics">
              {"semantic_similarity" in metrics && <Ring value={metrics.semantic_similarity} label="Faithfulness" />}
              {"coverage" in metrics && <Ring value={metrics.coverage} label="Coverage" />}
              <div className="stats">
                {otherMetrics.map(([k, v]) => (
                  <Stat key={k} label={k.replace(/_/g, " ")} value={v} digits={3} />
                ))}
                {Object.entries(timings).map(([k, v]) => (
                  <Stat key={k} label={k.replace(/_s$/, "").replace(/_/g, " ")} value={v} unit=" s" />
                ))}
              </div>
            </div>
          )}

          {result?.documents?.length > 1 && !isIndexResult && (
            <div className="per-doc">
              <h3>Per-document summaries</h3>
              {result.documents.map((d) => (
                <details key={d.source} className="glass card">
                  <summary title={d.source}>{d.source}</summary>
                  <div className="markdown reading">
                    <ReactMarkdown>{d.summary || ""}</ReactMarkdown>
                  </div>
                </details>
              ))}
            </div>
          )}

          {result?.path && (
            <p className="muted small" title={result.path}>
              Saved in the summaries folder.
            </p>
          )}
        </article>
      )}
    </section>
  );
}
