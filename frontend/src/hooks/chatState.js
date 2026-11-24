export const initialChatState = {
  answer: "", sources: [], isLoading: false, status: "idle", activeModel: "",
  error: "", progressStep: null, subQueries: [], messageId: null, attemptId: null,
  requestId: null, releaseId: null,
};

/** Keep streamed text scoped to a single provider attempt. */
export function chatReducer(state, action) {
  if (action.type === "reset") return { ...initialChatState };
  if (action.type === "start") return { ...initialChatState, isLoading: true, status: "retrieving" };
  if (action.type === "failure") {
    return { ...state, error: action.error, status: "error", isLoading: false, progressStep: null };
  }
  if (action.type !== "event") return state;
  const { type, data } = action.event;
  switch (type) {
    case "meta":
      return { ...state, requestId: data.request_id, releaseId: data.release_id };
    case "progress":
      return { ...state, progressStep: data };
    case "decomposition":
      return { ...state, subQueries: data.sub_queries || [] };
    case "sources":
      return { ...state, sources: data.sources || [], progressStep: null };
    case "generation_start":
      return { ...state, answer: "", attemptId: data.attempt_id, activeModel: data.model,
        status: "streaming", progressStep: null };
    case "token":
      if (data.attempt_id !== state.attemptId) return state;
      return { ...state, answer: state.answer + (data.token || ""), activeModel: data.model || state.activeModel };
    case "done":
      if (data.attempt_id !== state.attemptId) return state;
      return { ...state, answer: data.full_answer, messageId: data.message_id,
        activeModel: data.model || state.activeModel, status: "done", isLoading: false, progressStep: null };
    case "error":
      return { ...state, error: data.message || "The request failed. Please try again.",
        status: "error", isLoading: false, progressStep: null };
    default:
      return state;
  }
}
