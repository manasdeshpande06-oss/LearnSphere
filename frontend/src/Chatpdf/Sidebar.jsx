"use client";

import { useState } from "react";
import { useNavigate } from "react-router-dom";
import "./Sidebar.css";
import { FileText, Trash2, Plus, ChevronDown, ChevronRight, Play, Globe, StickyNote, ArrowLeft } from "lucide-react";

const SHOW_LOCAL_ONLY_WORKSPACE_CONTROLS = false;

export default function Sidebar({
  notebooks,
  onSelectNotebook,
  selectedNotebook,
  onNewNotebook,
  onSelectSource,
  selectedSource,
  onDeleteNotebook,
  onDeleteSource,
  showLocalControls = SHOW_LOCAL_ONLY_WORKSPACE_CONTROLS,
}) {
  const navigate = useNavigate();
  const [expandedNotebooks, setExpandedNotebooks] = useState({ "default-workspace": true });
  const [viewingNote, setViewingNote] = useState(null);

  const toggleNotebook = (e, notebookId) => {
    e.stopPropagation();
    setExpandedNotebooks((prev) => ({
      ...prev,
      [notebookId]: !prev[notebookId],
    }));
  };

  return (
    <>
      <div className="sidebar-3">
        <div className="sidebar-header-3">
          <h1 className="sidebar-title-3">Sources</h1>
        </div>

        <div className="sources-list-3">
          {notebooks?.map((nb) => {
            const nbId = nb._id || nb.id;
            const selectedId = selectedNotebook?._id || selectedNotebook?.id;
            const isExpanded = expandedNotebooks[nbId] ?? true;

            return (
              <div key={nbId} className="notebook-container">
                <div
                  className={`source-item-3 ${selectedId === nbId ? "active-3" : ""}`}
                  onClick={() => onSelectNotebook(nb)}
                >
                  <div className="source-icon-3">
                    <FileText size={18} />
                  </div>

                  <div className="source-info-3">
                    <p className="source-title-3">{nb.name}</p>
                    <span className="source-type-3">{nb.sources?.length || 0} sources</span>
                  </div>

                  <button className="expand-btn" onClick={(e) => toggleNotebook(e, nbId)}>
                    {isExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                  </button>

                  {showLocalControls && (
                    <button
                      className="delete-btn-3"
                      title="Delete"
                      onClick={(e) => {
                        e.stopPropagation();
                        if (confirm("Delete this workspace?")) onDeleteNotebook(nbId);
                      }}
                    >
                      <Trash2 size={16} />
                    </button>
                  )}
                </div>

                {isExpanded && (
                  <div className="notebook-sources-list">
                    {nb.sources?.map((source) => (
                      <div key={source._id}>
                        <div
                          className={`notebook-source-item ${selectedSource?._id === source._id ? "active-source" : ""}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectSource(source);
                          }}
                        >
                          <span className="source-icon-small">
                            {source.type === "pdf" ? (
                              <FileText size={14} />
                            ) : source.type === "youtube" ? (
                              <Play size={14} />
                            ) : (
                              <Globe size={14} />
                            )}
                          </span>
                          <span className="source-name-small" title={source.originalName}>
                            {source.originalName}
                          </span>

                          {showLocalControls && (
                            <button
                              className="delete-btn-3"
                              style={{ marginLeft: "auto", opacity: 1 }}
                              onClick={(e) => {
                                e.stopPropagation();
                                if (confirm("Remove this source from view?")) onDeleteSource(source._id);
                              }}
                            >
                              <Trash2 size={12} />
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                    {(!nb.sources || nb.sources.length === 0) && (
                      <div className="no-sources-msg">No sources yet</div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="sidebar-footer-3" style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
          {showLocalControls && (
            <button className="new-chat-btn-3" onClick={onNewNotebook}>
              <Plus size={18} />
              New Notebook
            </button>
          )}
          <button
            className="new-chat-btn-3"
            style={{ background: "transparent", border: "1px solid rgba(255,255,255,0.2)" }}
            onClick={() => navigate("/dashboard")}
          >
            <ArrowLeft size={16} />
            Back to Dashboard
          </button>
        </div>
      </div>

      {viewingNote && (
        <div className="note-modal-overlay" onClick={() => setViewingNote(null)}>
          <div className="note-modal" onClick={(e) => e.stopPropagation()}>
            <div className="note-modal-header">
              <div className="note-modal-title">
                <StickyNote size={18} /> Note
              </div>
              <button className="note-modal-close" onClick={() => setViewingNote(null)}>
                ✕
              </button>
            </div>
            <div className="note-modal-body">
              <pre className="note-modal-text">{viewingNote.text}</pre>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
