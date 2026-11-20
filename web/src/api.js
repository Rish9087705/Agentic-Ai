// All HTTP / SSE helpers for the backend (same origin, /api prefix).

async function json(res) {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.detail) msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      else if (body.message) msg = body.message;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

const postJson = (url, body, method = "POST") =>
  fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---- info / stats / sources / summaries ------------------------------------
export const getInfo = () => fetch("/api/info").then(json);
export const getStats = () => fetch("/api/stats").then(json);
export const getSources = () => fetch("/api/sources").then(json);
export const deleteSource = (source) =>
  fetch(`/api/sources/${encodeURIComponent(source)}`, { method: "DELETE" }).then(json);
export const getSummaries = () => fetch("/api/summaries").then(json);
export const getSummary = (name) => fetch(`/api/summaries/${encodeURIComponent(name)}`).then(json);
export const deleteSummary = (name) =>
  fetch(`/api/summaries/${encodeURIComponent(name)}`, { method: "DELETE" }).then(json);
export const summaryDownloadUrl = (name, fmt) =>
  `/api/summaries/${encodeURIComponent(name)}/download?fmt=${encodeURIComponent(fmt)}`;
export const pageImageUrl = (source, page, q) =>
  `/api/page?source=${encodeURIComponent(source)}&page=${encodeURIComponent(page)}&q=${encodeURIComponent(
    (q || "").slice(0, 80)
  )}`;

// ---- sessions ---------------------------------------------------------------
export const getSessions = () => fetch("/api/sessions").then(json);
export const createSession = (title) => postJson("/api/sessions", title ? { title } : {}).then(json);
export const getSession = (id) => fetch(`/api/sessions/${encodeURIComponent(id)}`).then(json);
export const renameSession = (id, title) =>
  postJson(`/api/sessions/${encodeURIComponent(id)}`, { title }, "PATCH").then(json);
export const deleteSession = (id) =>
  fetch(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }).then(json);

// ---- jobs -------------------------------------------------------------------
export function startFilesJob(files, mode) {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  form.append("mode", mode);
  return fetch("/api/jobs/files", { method: "POST", body: form }).then(json);
}
export const startYoutubeJob = (url, mode) => postJson("/api/jobs/youtube", { url, mode }).then(json);
export const startUrlJob = (url, mode) => postJson("/api/jobs/url", { url, mode }).then(json);

/** Returns the audio blob, or null when the backend has no TTS (501). */
export async function speak(text) {
  const res = await postJson("/api/speak", { text });
  if (res.status === 501) return null;
  if (!res.ok) throw new Error(`Speech failed (${res.status})`);
  return res.blob();
}

/**
 * Subscribe to a job's SSE stream. `handlers` maps event name -> fn(data).
 * Returns a function that closes the stream.
 */
export function watchJob(jobId, handlers) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  const parse = (e) => {
    try {
      return JSON.parse(e.data);
    } catch {
      return { message: e.data };
    }
  };
  for (const name of ["status", "token", "summary", "error", "done"]) {
    es.addEventListener(name, (e) => {
      handlers[name]?.(parse(e));
      if (name === "done" || name === "error") es.close();
    });
  }
  es.onerror = () => {
    if (es.readyState === EventSource.CLOSED) return;
    es.close();
    handlers.error?.({ message: "Connection to the server was lost." });
  };
  return () => es.close();
}

/** Tiny SSE parser for fetch() responses: calls onEvent(name, data) per message. */
async function readSse(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let event = "message";
  let dataLines = [];
  const flush = () => {
    if (dataLines.length) {
      const raw = dataLines.join("\n");
      let data;
      try {
        data = JSON.parse(raw);
      } catch {
        data = raw;
      }
      onEvent(event, data);
    }
    event = "message";
    dataLines = [];
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, idx).replace(/\r$/, "");
      buffer = buffer.slice(idx + 1);
      if (line === "") flush();
      else if (line.startsWith(":")) continue;
      else if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
    }
  }
  flush();
}

/**
 * Ask a question. `handlers`: {sources, token, done, error}.
 * Returns an AbortController so the caller can cancel.
 */
export function ask({ question, history, topK, source, sessionId }, handlers) {
  const controller = new AbortController();
  const body = { question, history };
  if (topK) body.top_k = topK;
  if (source) body.source = source;
  if (sessionId) body.session_id = sessionId;
  fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: controller.signal,
  })
    .then(async (res) => {
      if (!res.ok) {
        let msg = `Request failed (${res.status})`;
        try {
          const b = await res.json();
          msg = b.detail || b.message || msg;
        } catch {
          /* ignore */
        }
        throw new Error(msg);
      }
      await readSse(res, (name, data) => handlers[name]?.(data));
    })
    .catch((err) => {
      if (err.name !== "AbortError") handlers.error?.({ message: err.message });
    });
  return controller;
}

// ---- small helpers shared by components --------------------------------------
export function fmtRelative(unix) {
  if (!unix) return "";
  const diff = Math.max(0, Date.now() / 1000 - unix);
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
  if (diff < 7 * 86400) return `${Math.floor(diff / 86400)} d ago`;
  return new Date(unix * 1000).toLocaleDateString();
}
