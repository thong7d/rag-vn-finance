import { useState, useReducer, useCallback, useRef, useEffect } from "react";
import { streamAsk, ensureIdentity, getSessionId, newSession, persistSession } from "../services/api";
import { chatReducer, initialChatState } from "./chatState";

export function useChat() {
  const [state, dispatch] = useReducer(chatReducer, initialChatState);
  const [sessionId, setSessionId] = useState(() => getSessionId() || newSession());
  const [userId, setUserId] = useState(null);
  const [etaRemaining, setEtaRemaining] = useState(0);
  const requestRef = useRef(null);

  useEffect(() => () => requestRef.current?.abort(), []);
  useEffect(() => {
    let active = true;
    ensureIdentity().then((identity) => {
      if (active) {
        setUserId(identity.user_id);
        setSessionId(getSessionId() || newSession());
      }
    }).catch(() => {
      if (active) dispatch({ type: "failure", error: "Could not initialize a session. Please try again." });
    });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    const eta = state.progressStep?.eta_s || 0;
    const deadline = Date.now() + eta * 1000;
    const tick = () => setEtaRemaining(Math.max(0, Math.ceil((deadline - Date.now()) / 1000)));
    tick();
    if (!eta) return;
    const timer = setInterval(tick, 1000);
    return () => clearInterval(timer);
  }, [state.progressStep]);

  const reset = useCallback(() => {
    requestRef.current?.abort();
    requestRef.current = null;
    dispatch({ type: "reset" });
  }, []);

  const selectSession = useCallback((sid) => {
    reset();
    persistSession(sid);
    setSessionId(sid);
  }, [reset]);

  const startNewSession = useCallback(() => {
    const sid = newSession();
    selectSession(sid);
    return sid;
  }, [selectSession]);

  const submit = useCallback(async (question, decompose = false) => {
    if (!question.trim() || requestRef.current) return;
    const controller = new AbortController();
    requestRef.current = controller;
    dispatch({ type: "start" });
    try {
      const identity = await ensureIdentity();
      if (controller.signal.aborted) return;
      setUserId(identity.user_id);
      const activeSessionId = getSessionId() || newSession();
      for await (const event of streamAsk(question, decompose, activeSessionId, { signal: controller.signal })) {
        if (requestRef.current !== controller) return;
        dispatch({ type: "event", event });
      }
    } catch (error) {
      if (!controller.signal.aborted && requestRef.current === controller) {
        dispatch({ type: "failure", error: classifyNetworkError(error) });
      }
    } finally {
      if (requestRef.current === controller) requestRef.current = null;
    }
  }, []);

  return { ...state, etaRemaining, sessionId, userId, submit, reset, selectSession, startNewSession };
}

function classifyNetworkError(error) {
  const text = (error.message || "").toLowerCase();
  if (/failed to fetch|networkerror|load failed|network request failed/.test(text)) {
    return "Cannot reach the service. Please try again.";
  }
  if (/timeout|timed out/.test(text)) return "The request timed out. Please try again.";
  return error.message || "The request failed. Please try again.";
}
