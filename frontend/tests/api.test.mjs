import assert from "node:assert/strict";
import test from "node:test";

let serial = 0;
async function apiWith(fetcher) {
  const storage = new Map([["rag_session_id", "legacy-session"]]);
  globalThis.localStorage = {
    getItem: (key) => storage.get(key) || null,
    setItem: (key, value) => storage.set(key, value),
  };
  globalThis.fetch = fetcher;
  return import("../src/services/api.js?case=" + (++serial));
}

test("bootstraps once and replaces the unsigned legacy active session", async () => {
  let requests = 0;
  const api = await apiWith(async (url, options) => {
    requests++;
    assert.equal(url, "/api/identity");
    assert.equal(options.credentials, "same-origin");
    return Response.json({ user_id: "guest:server-issued", new_identity: true });
  });
  const first = await api.ensureIdentity();
  await api.ensureIdentity();
  assert.equal(first.user_id, "guest:server-issued");
  assert.notEqual(api.getSessionId(), "legacy-session");
  assert.equal(requests, 1);
});

test("ask transmits the active session and abort signal without a client user_id", async () => {
  let sent;
  let sentOptions;
  const api = await apiWith(async (url, options) => {
    if (url === "/api/identity") return Response.json({ user_id: "guest:server", new_identity: false });
    sent = JSON.parse(options.body);
    sentOptions = options;
    return new Response('event: done\ndata: {"full_answer":"ok"}\n\n');
  });
  const controller = new AbortController();
  for await (const event of api.streamAsk("question", false, "active-session", { signal: controller.signal })) {
    assert.equal(event.type, "done");
  }
  assert.equal(sent.session_id, "active-session");
  assert.equal("user_id" in sent, false);
  assert.equal(sentOptions.signal, controller.signal);
});

test("history does not query by a browser-supplied user ID", async () => {
  const urls = [];
  const api = await apiWith(async (url) => {
    urls.push(url);
    return Response.json(url === "/api/identity"
      ? { user_id: "guest:server", new_identity: false } : { sessions: [] });
  });
  await api.fetchSessions();
  assert.equal(urls.at(-1), "/api/sessions?limit=20");
});

test("history page forwards offset and can be aborted by its owner", async () => {
  let sent;
  const api = await apiWith(async (url, options) => {
    if (url === "/api/identity") return Response.json({ user_id: "guest:server", new_identity: false });
    sent = { url, options };
    return Response.json({ sessions: [] });
  });
  const controller = new AbortController();
  await api.fetchSessions(20, { offset: 40, signal: controller.signal });
  assert.equal(sent.url, "/api/sessions?limit=20&offset=40");
  controller.abort();
  assert.equal(sent.options.signal.aborted, true);
});

test("feedback errors are not reported as successful votes", async () => {
  const api = await apiWith(async (url) => {
    if (url === "/api/identity") return Response.json({ user_id: "guest:server", new_identity: false });
    return Response.json({ detail: { message: "Storage unavailable." } }, { status: 503 });
  });
  await assert.rejects(api.submitFeedback("message", "up"), /503|unavailable/i);
});

test("aborting while identity is pending prevents the history request", async () => {
  let resolveIdentity;
  const urls = [];
  const api = await apiWith((url) => {
    urls.push(url);
    return new Promise((resolve) => { resolveIdentity = resolve; });
  });
  const controller = new AbortController();
  const pending = api.fetchSessions(20, { signal: controller.signal });
  controller.abort();
  resolveIdentity(Response.json({ user_id: "guest:server", new_identity: false }));
  await assert.rejects(pending, { name: "AbortError" });
  assert.deepEqual(urls, ["/api/identity"]);
});
