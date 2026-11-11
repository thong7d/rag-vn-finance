import assert from "node:assert/strict";
import test from "node:test";
import { chatReducer, initialChatState } from "../src/hooks/chatState.js";

const event = (state, type, data) => chatReducer(state, { type: "event", event: { type, data } });

test("fallback reset discards the abandoned answer and late tokens", () => {
  let state = chatReducer(initialChatState, { type: "start" });
  state = event(state, "generation_start", { attempt_id: "first", model: "A" });
  state = event(state, "token", { attempt_id: "first", token: "partial" });
  state = event(state, "generation_start", { attempt_id: "second", model: "B" });
  state = event(state, "token", { attempt_id: "first", token: "stale" });
  state = event(state, "token", { attempt_id: "second", token: "final" });
  assert.equal(state.answer, "final");
  assert.equal(state.activeModel, "B");
});

test("done replaces text with the committed authoritative answer", () => {
  let state = event(initialChatState, "generation_start", { attempt_id: "a", model: "A" });
  state = event(state, "token", { attempt_id: "a", token: "temporary" });
  state = event(state, "done", { attempt_id: "a", full_answer: "committed", message_id: "m1" });
  assert.equal(state.answer, "committed");
  assert.equal(state.messageId, "m1");
  assert.equal(state.status, "done");
  assert.equal(state.isLoading, false);
});

test("reset clears message and attempt identity", () => {
  const state = chatReducer({ ...initialChatState, answer: "old", messageId: "m1", attemptId: "a" }, { type: "reset" });
  assert.deepEqual(state, initialChatState);
});

test("terminal error cannot leave a spinner running", () => {
  const state = event({ ...initialChatState, isLoading: true }, "error", { message: "failed" });
  assert.equal(state.status, "error");
  assert.equal(state.isLoading, false);
  assert.equal(state.error, "failed");
});
