import assert from "node:assert/strict";
import test from "node:test";
import { readChatStream } from "../src/services/sse.js";

function stream(text, size = 3, onCancel = () => {}) {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.slice(i, i + size));
      controller.close();
    },
    cancel: onCancel,
  });
}
async function collectEvents(events) {
  const result = [];
  for await (const event of events) result.push(event);
  return result;
}
const collect = (body) => collectEvents(readChatStream(body));

for (const newline of ["\n", "\r\n", "\r"]) {
  test("parses fragmented UTF-8 events with " + JSON.stringify(newline), async () => {
    const frames = [
      'event: token', 'data: {"token":"Tiếng Việt"}', '',
      'event: done', 'data: {"full_answer":"Tiếng Việt"}', '', '',
    ].join(newline);
    const events = await collect(stream(frames));
    assert.deepEqual(events.map((e) => e.type), ["token", "done"]);
    assert.equal(events[0].data.token, "Tiếng Việt");
  });
}

test("ignores heartbeat comments and joins multiline data", async () => {
  const events = await collect(stream(': keepalive\n\nevent: done\ndata: {"full_answer":\ndata: "ok"}\n\n'));
  assert.equal(events.length, 1);
  assert.equal(events[0].data.full_answer, "ok");
});

test("reports truncated streams rather than completing silently", async () => {
  await assert.rejects(collect(stream('event: token\ndata: {"token":"partial"}\n\n')), /terminal/i);
});

test("reports malformed event JSON", async () => {
  await assert.rejects(collect(stream('event: done\ndata: invalid\n\n')), /JSON|protocol/i);
});

test("stops at a terminal error event and cancels the underlying reader", async () => {
  let cancelled = false;
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('event: error\ndata: {"message":"failed"}\n\n'));
    },
    cancel() { cancelled = true; },
  });
  const events = await collect(body);
  assert.equal(events[0].type, "error");
  assert.equal(cancelled, true);
});

test("aborting a pending reader rejects and releases the stream", async () => {
  const abort = new AbortController();
  let cancelled = false;
  const body = new ReadableStream({ cancel() { cancelled = true; } });
  const result = collectEvents(readChatStream(body, { signal: abort.signal }));
  abort.abort();
  await assert.rejects(result, /abort/i);
  assert.equal(cancelled, true);
});

test("rejects oversized unfinished frames", async () => {
  await assert.rejects(
    collectEvents(readChatStream(stream("data: " + "x".repeat(1024)), { maxFrameChars: 128 })),
    /large|limit/i,
  );
});
