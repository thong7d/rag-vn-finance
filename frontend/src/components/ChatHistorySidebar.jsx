import { useEffect, useRef, useState } from "react";
import { fetchSessions } from "../services/api";

/**
 * ChatHistorySidebar — drawer displaying past chat sessions for the user.
 *
 * Props:
 *   isOpen: bool
 *   onClose: fn
 *   userId: string
 *   activeSessionId: string
 *   onSelectSession: fn(sessionId)
 *   onNewChat: fn()
 */
export default function ChatHistorySidebar({
  isOpen,
  onClose,
  userId,
  activeSessionId,
  onSelectSession,
  onNewChat,
}) {
  const [sessions, setSessions] = useState([]);
  const [loading, setLoading] = useState(false);
  const [hasMore, setHasMore] = useState(false);
  const [error, setError] = useState(null);
  const loadPage = useRef(null);

  useEffect(() => {
    if (!isOpen || !userId) return;
    let active = true;
    let pending = false;
    let offset = 0;
    const controller = new AbortController();
    setSessions([]);
    setHasMore(true);
    setError(null);
    async function loadSessions() {
      if (!active || pending || offset > 10000) return;
      pending = true;
      setLoading(true);
      setError(null);
      try {
        const res = await fetchSessions(20, { offset, signal: controller.signal });
        if (!active) return;
        const rows = res.sessions || [];
        offset += rows.length;
        setSessions((previous) => [...new Map([...previous, ...rows].map((row) => [row.session_id, row])).values()]);
        setHasMore(rows.length === 20 && offset <= 10000);
      } catch {
        if (active) setError("Could not load history. Please try again.");
      } finally {
        pending = false;
        if (active) setLoading(false);
      }
    }
    loadPage.current = loadSessions;
    void loadSessions();
    return () => { active = false; controller.abort(); loadPage.current = null; };
  }, [isOpen, userId, activeSessionId]);

  if (!isOpen) return null;

  return (
    <div className="sidebar-backdrop" onClick={onClose}>
      <div className="sidebar-container" onClick={(e) => e.stopPropagation()}>
        <div className="sidebar-header">
          <div className="sidebar-title">
            <span>📜</span> Chat History
          </div>
          <button className="sidebar-close-btn" onClick={onClose} title="Close sidebar">
            ✕
          </button>
        </div>

        <button
          className="new-chat-btn"
          onClick={() => {
            onNewChat();
            onClose();
          }}
        >
          ➕ New Chat Session
        </button>

        <div className="sidebar-body">
          {loading && sessions.length === 0 ? (
            <div className="sidebar-loading">Loading sessions...</div>
          ) : sessions.length === 0 ? (
            <div className="sidebar-empty">No past sessions found. Start asking questions!</div>
          ) : (
            <div className="session-list">
              {sessions.map((s) => {
                const isActive = s.session_id === activeSessionId;
                const dateStr = s.updated_at
                  ? new Date(s.updated_at).toLocaleDateString("vi-VN", {
                      day: "2-digit",
                      month: "2-digit",
                      hour: "2-digit",
                      minute: "2-digit",
                    })
                  : "";

                return (
                  <button
                    type="button"
                    key={s.session_id}
                    className={`session-item ${isActive ? "active" : ""}`}
                    onClick={() => {
                      onSelectSession(s.session_id);
                      onClose();
                    }}
                  >
                    <span className="session-question">{s.first_question || "New Chat"}</span>
                    <span className="session-date">{dateStr}</span>
                  </button>
                );
              })}
            </div>
          )}
          {error && <p role="alert">{error}</p>}
          {hasMore && (
            <button type="button" className="new-chat-btn" disabled={loading}
              onClick={() => loadPage.current?.()}>
              {loading ? "Loading history..." : error ? "Retry loading history" : "Load more history"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
