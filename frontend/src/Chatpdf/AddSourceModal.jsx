"use client";

import { useState } from "react";
import "./AddSourceModal.css";
import { X, FileUp, Youtube } from "lucide-react";

export default function AddSourceModal({ onClose, onAdd, notebookId }) {
  const [sourceType, setSourceType] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [formData, setFormData] = useState({
    file: null,
    url: "",
  });

  const handleFileSelect = (e) => {
    setErrorMsg("");
    setFormData({ ...formData, file: e.target.files[0] || null });
  };

  const handleAdd = async () => {
    setErrorMsg("");
    const finalPayload = {
      type: sourceType,
      notebookId,
    };

    if (sourceType === "pdf") {
      if (!formData.file) {
        setErrorMsg("Please select a PDF file.");
        return;
      }
      finalPayload.file = formData.file;
    } else if (sourceType === "youtube") {
      if (!formData.url.trim()) {
        setErrorMsg("Please enter a YouTube URL.");
        return;
      }
      finalPayload.url = formData.url.trim();
    }

    try {
      setSubmitting(true);
      await onAdd(finalPayload);
      setFormData({ file: null, url: "" });
      setSourceType(null);
    } catch (err) {
      setErrorMsg(err?.message || "Failed to ingest source.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-overlay-3" onClick={() => !submitting && onClose()}>
      <div className="modal-content-3" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header-3">
          <h2>Add Source</h2>
          <button className="close-btn-3" onClick={onClose} disabled={submitting}>
            <X size={24} />
          </button>
        </div>

        {!sourceType ? (
          <div className="source-type-grid-3">
            <button onClick={() => setSourceType("pdf")} className="source-type-btn-3">
              <FileUp size={32} />
              <span>Upload PDF</span>
            </button>

            <button onClick={() => setSourceType("youtube")} className="source-type-btn-3">
              <Youtube size={32} />
              <span>YouTube Link</span>
            </button>
          </div>
        ) : (
          <div className="source-form-3">
            <button
              className="back-btn-3"
              onClick={() => {
                setErrorMsg("");
                setSourceType(null);
              }}
              disabled={submitting}
            >
              ← Back
            </button>

            {sourceType === "pdf" && (
              <div className="form-group-3">
                <label>Upload PDF</label>
                <input type="file" accept=".pdf" onChange={handleFileSelect} disabled={submitting} />
              </div>
            )}

            {sourceType === "youtube" && (
              <div className="form-group-3">
                <label>YouTube URL</label>
                <input
                  type="url"
                  placeholder="https://www.youtube.com/watch?v=..."
                  value={formData.url}
                  onChange={(e) => {
                    setErrorMsg("");
                    setFormData({ ...formData, url: e.target.value });
                  }}
                  disabled={submitting}
                />
              </div>
            )}

            {errorMsg && (
              <p style={{ color: "#ef4444", fontSize: "0.875rem", margin: "0.25rem 0 0.75rem" }}>
                {errorMsg}
              </p>
            )}

            <button className="add-btn-3" onClick={handleAdd} disabled={submitting}>
              {submitting ? "Ingesting & Embedding..." : "Ingest Source"}
            </button>
            {submitting && (
              <p style={{ fontSize: "0.8rem", opacity: 0.75, marginTop: "0.5rem" }}>
                Chunking and indexing your source (larger sources may pause briefly if Gemini free-tier rate limits reset).
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
