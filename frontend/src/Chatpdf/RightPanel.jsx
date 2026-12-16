"use client";

import { useState, useEffect } from "react";
import "./RightPanel.css";
import {
  Lightbulb,
  BookOpen,
  BarChart3,
  FileText,
  Edit3,
  ChevronDown,
  Loader2,
} from "lucide-react";
import { generateRecall, gradeRecall, queryRag } from "./api";

export default function RightPanel({ activeSource, selectedNotebook, onNoteSaved, tracker }) {
  const [expandedSection, setExpandedSection] = useState(null);
  const [loading, setLoading] = useState(false);
  const [studyGuide, setStudyGuide] = useState(null);
  const [reportData, setReportData] = useState(null);
  const [recallQuestions, setRecallQuestions] = useState([]);
  const [recallAnswers, setRecallAnswers] = useState({});
  const [recallGrades, setRecallGrades] = useState({});
  const [summaryData, setSummaryData] = useState(null);

  const [isStudyModalOpen, setIsStudyModalOpen] = useState(false);
  const [isSummaryModalOpen, setIsSummaryModalOpen] = useState(false);

  const [noteText, setNoteText] = useState("");
  const [noteSaved, setNoteSaved] = useState(false);

  const activeSourceId =
    activeSource?.source_id || activeSource?._id || activeSource?.id || null;

  useEffect(() => {
    setRecallQuestions([]);
    setRecallAnswers({});
    setRecallGrades({});
    setStudyGuide(null);
    setReportData(null);
    setSummaryData(null);
  }, [activeSourceId]);

  useEffect(() => {
    if (!activeSourceId) {
      setNoteText("");
      return;
    }
    const saved = localStorage.getItem(`learnsphere_note_${activeSourceId}`) || "";
    setNoteText(saved);
  }, [activeSourceId]);

  const handleSaveNote = () => {
    if (!activeSourceId) return alert("Select a source first!");
    if (!noteText.trim()) return;
    localStorage.setItem(`learnsphere_note_${activeSourceId}`, noteText);
    setNoteSaved(true);
    setTimeout(() => setNoteSaved(false), 2000);
    if (onNoteSaved) onNoteSaved();
    if (tracker) tracker.logActivity("note");
  };

  const handleGenerateRecall = async () => {
    if (!activeSourceId) return alert("Select a source first!");
    setLoading(true);
    try {
      const data = await generateRecall(activeSourceId, 5);
      setRecallQuestions(data.questions || []);
    } catch (err) {
      alert(err.message || "Failed to generate active recall questions.");
    } finally {
      setLoading(false);
    }
  };

  const handleGradeQuestion = async (idx, q) => {
    const userAnswer = recallAnswers[idx];
    if (!userAnswer || !activeSourceId) return;
    setLoading(true);
    try {
      const grade = await gradeRecall({
        sourceId: activeSourceId,
        question: q.question,
        userAnswer,
        expectedAnswer: q.expected_answer,
        questionType: q.question_type,
      });
      setRecallGrades((prev) => ({ ...prev, [idx]: grade }));
    } catch (err) {
      alert(err.message || "Failed to grade answer.");
    } finally {
      setLoading(false);
    }
  };

  const handleStudy = async () => {
    if (!selectedNotebook && !activeSourceId) return alert("Select a source first!");
    if (studyGuide) {
      setIsStudyModalOpen(true);
      return;
    }

    setLoading(true);
    try {
      const data = await queryRag(
        "Create a concise structured study guide from these sources with citations.",
        activeSourceId
      );
      setStudyGuide(data.answer);
      setIsStudyModalOpen(true);
      if (tracker) tracker.logActivity("guide");
    } catch (err) {
      alert(err.message || "Failed to generate study guide");
    } finally {
      setLoading(false);
    }
  };

  const handleReport = async () => {
    if (!selectedNotebook && !activeSourceId) return alert("Select a source first!");
    setLoading(true);
    try {
      const data = await queryRag(
        "Summarize the key topics and concepts covered in this material with citations.",
        activeSourceId
      );
      setReportData(data.answer);
    } catch (err) {
      alert(err.message || "Failed to generate report");
    } finally {
      setLoading(false);
    }
  };

  const handleSummary = async () => {
    if (!selectedNotebook && !activeSourceId) return alert("Select a source first!");
    if (summaryData) {
      setIsSummaryModalOpen(true);
      return;
    }

    setLoading(true);
    try {
      const data = await queryRag(
        "Create a detailed summary of the uploaded content with inline citations.",
        activeSourceId
      );
      setSummaryData(data.answer);
      setIsSummaryModalOpen(true);
      if (tracker) tracker.logActivity("summary");
    } catch (err) {
      alert(err.message || "Failed to generate summary.");
    } finally {
      setLoading(false);
    }
  };

  const features = [
    {
      id: "recall",
      icon: Lightbulb,
      label: "Active Recall Quiz",
      description: "Test retention & track weak topics",
      action: handleGenerateRecall,
      content:
        recallQuestions.length > 0 ? (
          <div className="report-content-3">
            {recallQuestions.map((q, idx) => (
              <div key={idx} style={{ marginBottom: "1rem", fontSize: "12px" }}>
                <p style={{ fontWeight: 600 }}>
                  {idx + 1}. {q.question} <span style={{ opacity: 0.7 }}>{q.citation_label}</span>
                </p>
                {q.options?.length > 0 ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: "4px", margin: "6px 0" }}>
                    {q.options.map((opt, optIdx) => (
                      <label key={optIdx} style={{ display: "flex", gap: "6px", alignItems: "center" }}>
                        <input
                          type="radio"
                          name={`recall-${idx}`}
                          value={opt}
                          checked={recallAnswers[idx] === opt}
                          onChange={(e) => setRecallAnswers((prev) => ({ ...prev, [idx]: e.target.value }))}
                        />
                        <span>{opt}</span>
                      </label>
                    ))}
                  </div>
                ) : (
                  <input
                    type="text"
                    placeholder="Type your answer..."
                    value={recallAnswers[idx] || ""}
                    onChange={(e) => setRecallAnswers((prev) => ({ ...prev, [idx]: e.target.value }))}
                    style={{ width: "100%", padding: "4px 6px", margin: "6px 0" }}
                  />
                )}
                <button
                  className="feature-btn-3"
                  onClick={() => handleGradeQuestion(idx, q)}
                  disabled={!recallAnswers[idx] || loading}
                >
                  Check Answer
                </button>
                {recallGrades[idx] && (
                  <p style={{ marginTop: "4px", color: recallGrades[idx].is_correct ? "#22c55e" : "#f97316" }}>
                    Score: {Math.round(recallGrades[idx].score * 100)}% — {recallGrades[idx].feedback}
                  </p>
                )}
              </div>
            ))}
          </div>
        ) : null,
    },
    { id: "guide", icon: BookOpen, label: "Study Guide", description: "Key concepts & topics", action: handleStudy, content: null },
    {
      id: "reports",
      icon: BarChart3,
      label: "Key Concepts",
      description: "Topic breakdown with citations",
      action: handleReport,
      content: reportData ? (
        <div className="report-content-3">
          <pre style={{ whiteSpace: "pre-wrap", fontSize: "12px" }}>{reportData}</pre>
        </div>
      ) : null,
    },
    {
      id: "summary",
      icon: FileText,
      label: "Summary",
      description: "Generate grounded summary",
      action: handleSummary,
      content: summaryData ? (
        <div className="report-content-3">
          <pre style={{ whiteSpace: "pre-wrap", fontSize: "12px" }}>{summaryData}</pre>
        </div>
      ) : null,
    },
  ];

  return (
    <>
      <div className="right-panel-3">
        <div className="panel-header-3">
          <h2 className="panel-title-3">Learning Tools</h2>
        </div>

        <div className="features-grid-3">
          {features.map((feature) => {
            const Icon = feature.icon;
            const isExpanded = expandedSection === feature.id;
            return (
              <div key={feature.id} className={`feature-card-3 ${isExpanded ? "expanded-3" : ""}`}>
                <div className="feature-header-3" onClick={() => setExpandedSection(isExpanded ? null : feature.id)}>
                  <Icon size={24} className="feature-icon-3" />
                  <div className="feature-text-3">
                    <p className="feature-label-3">{feature.label}</p>
                    <p className="feature-description-3">{feature.description}</p>
                  </div>
                  <ChevronDown className={`chevron-3 ${isExpanded ? "rotated-3" : ""}`} size={20} />
                </div>
                {isExpanded && (
                  <div className="feature-content-3">
                    {!feature.content && !loading && (
                      <>
                        <p>{activeSourceId ? "Ready to generate." : "Select an ingested source first."}</p>
                        <button className="feature-btn-3" onClick={feature.action} disabled={!activeSourceId}>
                          Generate
                        </button>
                      </>
                    )}
                    {loading && (
                      <div className="loading-indicator">
                        <Loader2 size={16} className="spin" /> Generating...
                      </div>
                    )}
                    {feature.content && (
                      <>
                        {feature.content}
                        <button className="regen-btn-3" onClick={feature.action}>
                          Regenerate
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="notes-section-3">
          <div className="notes-header-3">
            <Edit3 size={20} />
            <h3>Notes</h3>
            {noteSaved && <span className="note-saved-badge">Saved!</span>}
          </div>
          <textarea
            className="notes-textarea-3"
            placeholder={activeSourceId ? "Take notes while studying..." : "Select a source to take notes"}
            value={noteText}
            onChange={(e) => setNoteText(e.target.value)}
            disabled={!activeSourceId}
          />
          <button className="save-notes-btn-3" onClick={handleSaveNote} disabled={!activeSourceId || !noteText.trim()}>
            Save Notes
          </button>
        </div>
      </div>

      {isStudyModalOpen && (
        <div className="modal-overlay-3" onClick={() => setIsStudyModalOpen(false)}>
          <div className="modal-content-3" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header-3">
              <div className="modal-title-3">
                <BookOpen size={20} /> Study Guide
              </div>
              <button className="modal-close-btn-3" onClick={() => setIsStudyModalOpen(false)}>
                ✕
              </button>
            </div>
            <div className="modal-body-3">
              <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit" }}>{studyGuide}</pre>
            </div>
          </div>
        </div>
      )}

      {isSummaryModalOpen && summaryData && (
        <div className="modal-overlay-3" onClick={() => setIsSummaryModalOpen(false)}>
          <div className="modal-content-3" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header-3">
              <div className="modal-title-3">
                <FileText size={20} /> Summary
              </div>
              <button className="modal-close-btn-3" onClick={() => setIsSummaryModalOpen(false)}>
                ✕
              </button>
            </div>
            <div className="modal-body-3">
              <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit" }}>{summaryData}</pre>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
