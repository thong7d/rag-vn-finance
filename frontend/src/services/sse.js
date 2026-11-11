/** Read JSON chat events, retaining UTF-8 and line boundaries across network chunks. */
export async function* readChatStream(body, { signal, maxFrameChars = 262144 } = {}) {
  if (!body) throw new Error("Missing SSE response body");
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eventType = "message";
  let dataLines = [];
  let frameChars = 0;
  const onAbort = () => { void reader.cancel(signal.reason).catch(() => {}); };
  signal?.addEventListener("abort", onAbort, { once: true });

  try {
    while (true) {
      signal?.throwIfAborted();
      const { done, value } = await reader.read();
      signal?.throwIfAborted();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = /\r\n|\r|\n/.exec(buffer))) {
        // A trailing CR may be the first half of a CRLF in the next network chunk.
        if (!done && boundary[0] === "\r" && boundary.index === buffer.length - 1) break;
        const line = buffer.slice(0, boundary.index);
        buffer = buffer.slice(boundary.index + boundary[0].length);
        frameChars += line.length + 1;
        if (frameChars > maxFrameChars) throw new Error("SSE frame exceeds size limit");
        if (line === "") {
          if (dataLines.length) {
            let data;
            try {
              data = JSON.parse(dataLines.join("\n"));
            } catch (cause) {
              throw new Error("Invalid JSON in SSE protocol", { cause });
            }
            yield { type: eventType, data };
            if (eventType === "done" || eventType === "error") return;
          }
          eventType = "message";
          dataLines = [];
          frameChars = 0;
        } else if (!line.startsWith(":")) {
          const colon = line.indexOf(":");
          const field = colon < 0 ? line : line.slice(0, colon);
          const raw = colon < 0 ? "" : line.slice(colon + 1);
          const text = raw.startsWith(" ") ? raw.slice(1) : raw;
          if (field === "event") eventType = text;
          if (field === "data") dataLines.push(text);
        }
      }
      if (frameChars + buffer.length > maxFrameChars) throw new Error("SSE frame exceeds size limit");
      if (done) throw new Error("Stream ended before a terminal event");
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
