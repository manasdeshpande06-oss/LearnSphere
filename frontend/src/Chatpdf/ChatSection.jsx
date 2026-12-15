import { useState } from "react"
import "./ChatSection.css"
import { Send, Paperclip, Plus } from "lucide-react"
import SourceViewer from "./SourceViewer"

export default function ChatSection({ messages, onSendMessage, onAddSource, selectedNotebook, activeSource, onCloseSource, tracker }) {
  const [input, setInput] = useState("")

  const handleSubmit = (e) => {
    e.preventDefault()
    if (input.trim()) {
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
                  <div>{msg.streaming && !msg.text ? "Thinking..." : msg.text}</div>
                  {msg.sender === "ai" && !msg.streaming && (msg.refused || msg.cacheHit || (msg.citations && msg.citations.length > 0)) && (
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: "6px",
                        marginTop: "8px",
                        fontSize: "0.75rem",
                      }}
                    >
                      {msg.refused && (
                        <span
                          style={{
                            padding: "2px 8px",
                            borderRadius: "999px",
                            background: "rgba(249, 115, 22, 0.16)",
                            color: "#ea580c",
                            fontWeight: 600,
                          }}
                        >
                          Refused (Out of Scope)
                        </span>
                      )}
                      {msg.cacheHit && (
                        <span
                          style={{
                            padding: "2px 8px",
                            borderRadius: "999px",
                            background: "rgba(16, 185, 129, 0.16)",
                            color: "#059669",
                            fontWeight: 600,
                          }}
                        >
                          Cached
                        </span>
                      )}
                      {msg.citations?.map((cit, idx) => (
                        <span
                          key={idx}
                          style={{
                            padding: "2px 8px",
                            borderRadius: "999px",
                            background: "rgba(59, 130, 246, 0.14)",
                            color: "#2563eb",
                            fontWeight: 500,
                          }}
                        >
                          {cit}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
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
              <button type="submit" className="send-btn-3" title="Send message" disabled={!selectedNotebook || !input.trim()}>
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
