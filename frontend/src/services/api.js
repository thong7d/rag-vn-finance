import { readChatStream } from "./sse.js";

const API_BASE = import.meta.env?.VITE_API_URL || "";
let identityPromise = null;

async function readJSON(response) {
  if (!response.ok) throw new Error("HTTP " + response.status + ": request could not be completed.");
  const data = await response.json();
  if (data?.status === "error" || data?.status === "disabled") {
    throw new Error("The requested operation is unavailable.");
  }
  return data;
}

export function getSessionId() {
  return localStorage.getItem("rag_session_id") || "";
}

export function persistSession(sessionId) {
  localStorage.setItem("rag_session_id", sessionId);
}

export function newSession() {
  const sessionId = crypto.randomUUID();
  persistSession(sessionId);
  return sessionId;
}

/** The cookie is HttpOnly; JavaScript never stores or reads the capability. */
export function ensureIdentity() {
  if (!identityPromise) {
    identityPromise = fetch(API_BASE + "/api/identity", {
      method: "POST", credentials: "same-origin", signal: AbortSignal.timeout(10000),
    }).then(readJSON).then((identity) => {
      if (identity.new_identity) newSession();
      return identity;
    }).catch((error) => {
      identityPromise = null;
      throw error;
    });
  }
  return identityPromise;
}

export async function* streamAsk(question, decompose = false, sessionId = "", { signal } = {}) {
  await ensureIdentity();
  const response = await fetch(API_BASE + "/api/ask", {
    method: "POST", credentials: "same-origin", signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, decompose, session_id: sessionId || getSessionId() }),
  });
  if (!response.ok) throw new Error("HTTP " + response.status + ": request could not be completed.");
  yield* readChatStream(response.body, { signal });
}

export async function submitFeedback(messageId, vote, comment = "") {
  await ensureIdentity();
  return readJSON(await fetch(API_BASE + "/api/feedback", {
    method: "POST", credentials: "same-origin", signal: AbortSignal.timeout(8000),
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message_id: messageId, vote, comment }),
  }));
}

export async function fetchSessions(limit = 20, { offset = 0, signal } = {}) {
  await ensureIdentity();
  signal?.throwIfAborted();
  const params = new URLSearchParams({ limit: String(limit) });
  if (offset) params.set("offset", String(offset));
  return readJSON(await fetch(API_BASE + "/api/sessions?" + params, {
    credentials: "same-origin", signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(8000)]) : AbortSignal.timeout(8000), cache: "no-store",
  }));
}

export async function fetchSessionMessages(sessionId, { signal } = {}) {
  await ensureIdentity();
  const combinedSignal = signal ? AbortSignal.any([signal, AbortSignal.timeout(8000)]) : AbortSignal.timeout(8000);
  return readJSON(await fetch(API_BASE + "/api/sessions/" + encodeURIComponent(sessionId) + "/messages", {
    credentials: "same-origin", signal: combinedSignal, cache: "no-store",
  }));
}

export async function fetchAdminMetrics(credential, { signal } = {}) {
  return readJSON(await fetch(API_BASE + "/api/admin/metrics", {
    headers: { Authorization: "Bearer " + credential },
    credentials: "same-origin", signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(8000)]) : AbortSignal.timeout(8000), cache: "no-store",
  }));
}

export async function checkHealth() {
  try {
    return (await fetch(API_BASE + "/readyz", { signal: AbortSignal.timeout(5000) })).ok;
  } catch {
    return false;
  }
}
