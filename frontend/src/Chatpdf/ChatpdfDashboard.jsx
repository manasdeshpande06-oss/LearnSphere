"use client";

import { useState, useEffect, useCallback, useRef } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import "./chat.css";
import Sidebar from "./Sidebar";
import ChatSection from "./ChatSection";
import RightPanel from "./RightPanel";
import CreateNotebookModal from "./CreateNotebookModal";
import AddSourceModal from "./AddSourceModal";
import { ingestYoutube, listDocuments, queryRagStream, uploadPdf } from "./api";
import { useAuth } from "../context/AuthContext";
import useStudyTracker from "../hooks/useStudyTracker";
import StudyTrackerWidget from "./StudyTrackerWidget";

const SHOW_STUDY_TRACKER_WIDGET = false;

export function getSourceId(source) {
  return source?.source_id || source?._id || source?.id || null;
}

export function normalizeSource(raw) {
  if (!raw) return null;
  const resolvedId = getSourceId(raw);
  if (!resolvedId) return null;
  const resolvedName =
    raw.originalName || raw.source_name || raw.name || raw.title || "Untitled Source";
  const resolvedType = raw.type || raw.source_type || "pdf";
  const resolvedUrl = raw.url || raw.source_uri || raw.storagePath || null;
  const resolvedChunks = raw.chunkCount ?? raw.chunk_count ?? raw.chunks_indexed ?? 0;

  return {
    ...raw,
    _id: resolvedId,
    id: resolvedId,
    source_id: resolvedId,
    originalName: resolvedName,
    source_name: resolvedName,
    name: resolvedName,
    title: resolvedName,
    type: resolvedType,
    source_type: resolvedType,
    chunkCount: resolvedChunks,
    chunk_count: resolvedChunks,
    url: resolvedUrl,
    source_uri: resolvedUrl,
    status: raw.status || "ingested",
  };
}

function mapDocsToWorkspace(docs) {
  const sources = (Array.isArray(docs) ? docs : [])
    .map(normalizeSource)
    .filter(Boolean);

  return {
    id: "default-workspace",
    _id: "default-workspace",
    name: "LearnSphere Sources",
    sources,
  };
}

export default function ChatpdfDashboard() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const requestedSourceId = searchParams.get("source");
  const { userLoggedIn } = useAuth();

  const [notebooks, setNotebooks] = useState([mapDocsToWorkspace([])]);
  const [selectedNotebook, setSelectedNotebook] = useState(mapDocsToWorkspace([]));
  const [activeSource, setActiveSource] = useState(null);
  const [notesVersion, setNotesVersion] = useState(0);

  const tracker = useStudyTracker({
    page: "ai_studio",
    notebookId: selectedNotebook?._id || selectedNotebook?.id || null,
  });

  const [isCreateNotebookOpen, setIsCreateNotebookOpen] = useState(false);
  const [isAddSourceOpen, setIsAddSourceOpen] = useState(false);
  const streamAbortRef = useRef(null);

  useEffect(() => {
    return () => {
      streamAbortRef.current?.abort();
    };
  }, []);

  const [messages, setMessages] = useState([
    {
      id: 1,
      sender: "ai",
      text: "Hello! Upload a PDF or add a YouTube lecture URL to start grounded Q&A and active recall.",
    },
  ]);

  useEffect(() => {
    const sourceName = activeSource?.originalName || activeSource?.source_name;
    setMessages((prev) => {
      if (prev.length !== 1 || prev[0]?.id !== 1) return prev;
      return [
        {
          id: 1,
          sender: "ai",
          text: sourceName
            ? `Ready with "${sourceName}". Ask a question in chat or use the Learning Tools panel for summaries, study guides, and active recall.`
            : "Hello! Upload a PDF or add a YouTube lecture URL to start grounded Q&A and active recall.",
        },
      ];
    });
  }, [activeSource]);

  useEffect(() => {
    if (!userLoggedIn) {
      navigate("/getstarted");
    }
  }, [userLoggedIn, navigate]);

  const fetchDocuments = useCallback(async (preferredSourceId = null) => {
    try {
      const docs = await listDocuments();
      const workspace = mapDocsToWorkspace(docs);
      const activeIds = new Set(workspace.sources.map((s) => s.source_id));
      try {
        for (let i = localStorage.length - 1; i >= 0; i -= 1) {
          const key = localStorage.key(i);
          if (key && key.startsWith("learnsphere_note_")) {
            const noteSourceId = key.slice("learnsphere_note_".length);
            if (!activeIds.has(noteSourceId)) {
              localStorage.removeItem(key);
            }
          }
        }
      } catch {
        // Ignore storage access errors in restricted contexts
      }
      setNotebooks([workspace]);
      setSelectedNotebook(workspace);
      setActiveSource((prev) => {
        const targetId = preferredSourceId || getSourceId(prev);
        if (targetId) {
          const match = workspace.sources.find((s) => getSourceId(s) === targetId);
          if (match) return match;
        }
        return workspace.sources[0] || null;
      });
    } catch (err) {
      console.error("Failed to fetch documents:", err);
      const empty = mapDocsToWorkspace([]);
      setNotebooks([empty]);
      setSelectedNotebook(empty);
      setActiveSource(null);
    }
  }, []);

  useEffect(() => {
    if (userLoggedIn) {
      fetchDocuments(requestedSourceId);
    }
  }, [userLoggedIn, requestedSourceId, fetchDocuments]);

  const handleCreateNotebook = async (notebookName) => {
    const newNb = { id: `nb-${Date.now()}`, _id: `nb-${Date.now()}`, name: notebookName, sources: [] };
    setNotebooks((prev) => [...prev, newNb]);
    setSelectedNotebook(newNb);
    setIsCreateNotebookOpen(false);
    setIsAddSourceOpen(true);
  };

  const handleAddSource = async (source) => {
    let result;
    if (source.type === "pdf") {
      result = await uploadPdf(source.file);
    } else if (source.type === "youtube") {
      result = await ingestYoutube(source.url);
    } else {
      throw new Error("Unsupported source type. Please upload a PDF or YouTube URL.");
    }

    const uploadedSource = normalizeSource({
      source_id: result.source_id,
      source_name: result.source_name,
      source_type: source.type,
      chunk_count: result.chunks_indexed,
      source_uri: source.url || null,
    });
    if (uploadedSource) {
      setActiveSource(uploadedSource);
    }

    await fetchDocuments(result.source_id);
    setIsAddSourceOpen(false);
    setMessages((prev) => [
      ...prev,
      {
        id: Date.now(),
        sender: "ai",
        text: `Indexed "${result.source_name}" (${result.chunks_indexed} chunks). Ask any question about it!`,
      },
    ]);
  };

  const handleDeleteNotebook = async (notebookId) => {
    setNotebooks((prev) => prev.filter((nb) => (nb._id || nb.id) !== notebookId));
    if ((selectedNotebook?._id || selectedNotebook?.id) === notebookId) {
      setSelectedNotebook(null);
      setActiveSource(null);
    }
  };

  const handleSelectSource = useCallback(
    (source, notebook = null) => {
      const normalized = normalizeSource(source);
      if (notebook) {
        setSelectedNotebook(notebook);
      } else {
        setSelectedNotebook((prev) => prev || notebooks[0] || null);
      }
      setActiveSource(normalized);
    },
    [notebooks]
  );

  const handleDeleteSource = async (sourceId) => {
    setNotebooks((prev) =>
      prev.map((nb) => ({
        ...nb,
        sources: (nb.sources || []).filter((s) => getSourceId(s) !== sourceId),
      }))
    );
    if (getSourceId(activeSource) === sourceId) {
      setActiveSource(null);
    }
  };

  const handleSendMessage = async (text) => {
    const userMessage = { id: Date.now(), sender: "user", text };
    const aiMessageId = Date.now() + 1;
    setMessages((prev) => [
      ...prev,
      userMessage,
      {
        id: aiMessageId,
        sender: "ai",
        text: "",
        statusText: "Searching documents...",
        citations: [],
        refused: false,
        cacheHit: false,
        streaming: true,
      },
    ]);

    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;

    try {
      await queryRagStream(text, getSourceId(activeSource), {
        signal: controller.signal,
        onStatus: (statusText) => {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === aiMessageId && !msg.text
                ? { ...msg, statusText: statusText || "Searching documents..." }
                : msg
            )
          );
        },
        onToken: (chunk) => {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === aiMessageId
                ? { ...msg, text: `${msg.text}${chunk}`, statusText: "" }
                : msg
            )
          );
        },
        onDone: (meta) => {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === aiMessageId
                ? {
                    ...msg,
                    citations: meta.citations || [],
                    refused: Boolean(meta.refused),
                    cacheHit: Boolean(meta.cache_hit),
                    statusText: "",
                    streaming: false,
                  }
                : msg
            )
          );
        },
      });
    } catch (err) {
      if (err?.name === "AbortError") {
        return;
      }
      console.error("Chat error:", err);
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === aiMessageId
            ? {
                ...msg,
                text: err.message || "Backend not responding.",
                statusText: "",
                streaming: false,
              }
            : msg
        )
      );
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === aiMessageId && msg.streaming
            ? { ...msg, statusText: "", streaming: false }
            : msg
        )
      );
    }
  };

  return (
    <div className="chat-pdf-container-3">
      <Sidebar
        sources={selectedNotebook?.sources || []}
        selectedSource={activeSource}
        onSelectSource={handleSelectSource}
        selectedNotebook={selectedNotebook}
        notebooks={notebooks}
        onSelectNotebook={setSelectedNotebook}
        onNewNotebook={() => setIsCreateNotebookOpen(true)}
        onDeleteNotebook={handleDeleteNotebook}
        onDeleteSource={handleDeleteSource}
        notesVersion={notesVersion}
      />

      <ChatSection
        messages={messages}
        onSendMessage={handleSendMessage}
        onAddSource={() => setIsAddSourceOpen(true)}
        selectedNotebook={selectedNotebook}
        activeSource={activeSource}
        onCloseSource={() => setActiveSource(null)}
        tracker={tracker}
      />

      <RightPanel
        activeSource={activeSource}
        selectedNotebook={selectedNotebook}
        onNoteSaved={() => setNotesVersion((v) => v + 1)}
        tracker={tracker}
      />

      {isCreateNotebookOpen && (
        <CreateNotebookModal
          onClose={() => setIsCreateNotebookOpen(false)}
          onCreate={handleCreateNotebook}
        />
      )}

      {isAddSourceOpen && (
        <AddSourceModal
          notebookId={selectedNotebook?.id || "default-workspace"}
          onClose={() => setIsAddSourceOpen(false)}
          onAdd={handleAddSource}
        />
      )}

      {SHOW_STUDY_TRACKER_WIDGET && <StudyTrackerWidget tracker={tracker} />}
    </div>
  );
}
