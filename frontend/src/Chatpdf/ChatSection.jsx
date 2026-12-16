import { useEffect, useRef, useState } from "react"
import "./ChatSection.css"
import { Send, Paperclip, Plus, FileText } from "lucide-react"
import SourceViewer from "./SourceViewer"

function formatCitationPill(rawCitation) {
  const trimmed = String(rawCitation || "").trim().replace(/^\[|\]$/g, "");
  if (!trimmed) return "";

  const splitIdx = trimmed.lastIndexOf(",");
  if (splitIdx === -1) {
    return trimmed.length > 28 ? `${trimmed.slice(0, 25)}…` : trimmed;
  }

  const rawName = trimmed.slice(0, splitIdx).trim().replace(/\.(pdf|yt)$/i, "");
  const locator = trimmed.slice(splitIdx + 1).trim();
  const shortName = rawName.length > 22 ? `${rawName.slice(0, 22).trimEnd()}…` : rawName;
  return locator ? `${shortName} · ${locator}` : shortName;
}

export default function ChatSection({ messages, onSendMessage, onAddSource, selectedNotebook, activeSource, onCloseSource, tracker }) {
  const [input, setInput] = useState("")
  const messagesEndRef = useRef(null)
  const isStreaming = messages.some((m) => m.streaming)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages])

  const handleSubmit = (e) => {
    e.preventDefault()
    if (input.trim() && !isStreaming) {
      onSendMessage(input)
      setInput("")
      // Log message activity for study tracking
      if (tracker) tracker.logActivity('message');
    }
  }

  return (
    <div className="chat-section-3">
      <div className={`chat-layout-container ${activeSource ? 'split-view' : ''}`}>

        {/* CHAT AREA */}
        <div className="chat-area-wrapper">
          <div className="chat-header-3">
            <div className="chat-title-group-3">
              <h2 className="chat-title-3">{selectedNotebook ? selectedNotebook.name : "Start a Conversation"}</h2>
              {selectedNotebook && selectedNotebook.sources && (
                <span className="chat-source-count-3">{selectedNotebook.sources.length} sources</span>
              )}
            </div>
            <button className="add-source-btn-3" onClick={onAddSource} title="Add Source">
              <Plus size={20} />
            </button>
          </div>

          <div className="chat-messages-3">
            {messages.map((msg) => (
              <div key={msg.id} className={`message-3 ${msg.sender}-3`}>
                <div className={`message-content-3 message-${msg.sender}-3`}>
                  {msg.streaming && !msg.text ? (
                    <div className="stream-status-3">
                      <span className="stream-status-dot-3" aria-hidden="true" />
                      <span>{msg.statusText || "Searching documents..."}</span>
                    </div>
                  ) : (
                    <div className="message-text-3">{msg.text}</div>
                  )}
                  {msg.sender === "ai" && !msg.streaming && (msg.refused || msg.cacheHit || (msg.citations && msg.citations.length > 0)) && (
                    <div className="message-meta-row-3">
                      {msg.refused && (
                        <span className="meta-pill-3 meta-pill-refused-3">
                          Refused (Out of Scope)
                        </span>
                      )}
                      {msg.cacheHit && (
                        <span className="meta-pill-3 meta-pill-cached-3">
                          Cached
                        </span>
                      )}
                      {msg.citations?.map((cit, idx) => (
                        <span
                          key={idx}
                          className="meta-pill-3 meta-pill-citation-3"
                          title={cit}
                        >
                          <FileText size={11} aria-hidden="true" />
                          <span>{formatCitationPill(cit)}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
            <div ref={messagesEndRef} />
          </div>

          <form className="chat-input-area-3" onSubmit={handleSubmit}>
            <div className="input-wrapper-3">
              <input
                type="text"
                placeholder={selectedNotebook ? "Ask a question about your document..." : "Select or create a notebook to start chatting"}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                className="chat-input-3"
                disabled={!selectedNotebook}
              />
              <button
                type="button"
                className="attachment-btn-3"
                title="Attach file or add source"
                onClick={onAddSource}
                disabled={!selectedNotebook}
              >
                <Paperclip size={20} />
              </button>
              <button type="submit" className="send-btn-3" title="Send message" disabled={!selectedNotebook || !input.trim() || isStreaming}>
                <Send size={20} />
              </button>
            </div>
          </form>
        </div>

        {/* SOURCE VIEWER AREA */}
        {activeSource && (
          <div className="source-viewer-wrapper">
            <SourceViewer source={activeSource} onClose={onCloseSource} tracker={tracker} />
          </div>
        )}

      </div>
    </div>
  )
}
