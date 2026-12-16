"use client";

import { useCallback, useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import {
  BookOpen,
  CheckCircle2,
  Eye,
  FileText,
  Layers,
  Loader2,
  RotateCcw,
  Shield,
  Sparkles,
} from "lucide-react";
import Sidebar from "../components/Dashboard/Sidebar";
import CreateStudyPlanModal from "../components/Dashboard/CreateStudyPlanModal";
import {
  generateFlashcards,
  getDueFlashcards,
  listDocuments,
  reviewFlashcard,
} from "../Chatpdf/api";
import { useAuth } from "../context/AuthContext";
import { useCredits } from "../context/CreditsContext";
import "./ActiveRecallPage.css";

function formatCitationBadge(rawCitation) {
  const trimmed = String(rawCitation || "").trim().replace(/^\[|\]$/g, "");
  if (!trimmed) return "Source";
  const splitIdx = trimmed.lastIndexOf(",");
  if (splitIdx === -1) {
    return trimmed.length > 30 ? `${trimmed.slice(0, 27)}…` : trimmed;
  }
  const name = trimmed.slice(0, splitIdx).trim().replace(/\.(pdf|yt)$/i, "");
  const locator = trimmed.slice(splitIdx + 1).trim();
  const shortName = name.length > 24 ? `${name.slice(0, 24).trimEnd()}…` : name;
  return locator ? `${shortName} · ${locator}` : shortName;
}

export default function ActiveRecallPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const { currentUser, userLoggedIn } = useAuth();
  const { usedCredits, availableCredits, totalCredits } = useCredits();

  const [sources, setSources] = useState([]);
  const [selectedSourceId, setSelectedSourceId] = useState(() => searchParams.get("source") || "");
  const [cardCount, setCardCount] = useState(5);

  const [cards, setCards] = useState([]);
  const [totalCards, setTotalCards] = useState(0);
  const [dueCount, setDueCount] = useState(0);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [isFlipped, setIsFlipped] = useState(false);

  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [submittingReview, setSubmittingReview] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [sessionStats, setSessionStats] = useState({
    reviewed: 0,
    recalled: 0,
    again: 0,
  });
  const [sessionComplete, setSessionComplete] = useState(false);
  const [isPlanModalOpen, setIsPlanModalOpen] = useState(false);

  useEffect(() => {
    if (!userLoggedIn) {
      navigate("/getstarted");
    }
  }, [userLoggedIn, navigate]);

  const loadDeck = useCallback(async (sourceId = "", includeAll = false) => {
    setLoading(true);
    setErrorMsg("");
    try {
      const [docsRes, dueRes] = await Promise.all([
        listDocuments().catch(() => []),
        getDueFlashcards(sourceId || null, includeAll),
      ]);
      setSources(Array.isArray(docsRes) ? docsRes : []);
      const fetchedCards = Array.isArray(dueRes?.cards) ? dueRes.cards : [];
      setCards(fetchedCards);
      setTotalCards(Number(dueRes?.total_cards || fetchedCards.length));
      setDueCount(Number(dueRes?.due_count ?? fetchedCards.length));
      setCurrentIndex(0);
      setIsFlipped(false);
      setSessionComplete(false);
      setSessionStats({ reviewed: 0, recalled: 0, again: 0 });
    } catch (err) {
      setErrorMsg(err.message || "Unable to load flashcard deck.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (userLoggedIn) {
      loadDeck(selectedSourceId, false);
    }
  }, [userLoggedIn, selectedSourceId, loadDeck]);

  const handleGenerate = async () => {
    setGenerating(true);
    setErrorMsg("");
    try {
      const res = await generateFlashcards(selectedSourceId || null, cardCount);
      const newCards = Array.isArray(res?.cards) ? res.cards : [];
      if (newCards.length === 0) {
        setErrorMsg("No flashcards were generated. Make sure you have uploaded a source first.");
        return;
      }
      await loadDeck(selectedSourceId, false);
    } catch (err) {
      setErrorMsg(
        err.message || "Failed to generate flashcards. Upload a PDF or YouTube source in AI Studio first."
      );
    } finally {
      setGenerating(false);
    }
  };

  const handleRateCard = async (confidence) => {
    const activeCard = cards[currentIndex];
    if (!activeCard || submittingReview) return;

    setSubmittingReview(true);
    setErrorMsg("");
    try {
      await reviewFlashcard(activeCard.id, confidence);
      const nextStats = {
        reviewed: sessionStats.reviewed + 1,
        recalled: sessionStats.recalled + (confidence === "again" ? 0 : 1),
        again: sessionStats.again + (confidence === "again" ? 1 : 0),
      };
      setSessionStats(nextStats);

      if (currentIndex + 1 < cards.length) {
        setCurrentIndex((idx) => idx + 1);
        setIsFlipped(false);
      } else {
        setSessionComplete(true);
      }
    } catch (err) {
      setErrorMsg(err.message || "Failed to save card review.");
    } finally {
      setSubmittingReview(false);
    }
  };

  const userName = currentUser?.email?.split("@")[0] || "User";
  const activeCard = cards[currentIndex] || null;
  const progressPct =
    cards.length > 0
      ? Math.round((((sessionComplete ? cards.length : currentIndex + 1) / cards.length)) * 100)
      : 0;

  return (
    <div className="dashboard-container loaded">
      <Sidebar
        userName={userName}
        credits={availableCredits}
        totalCredits={totalCredits}
        usedCredits={usedCredits}
        onCreateNew={() => setIsPlanModalOpen(true)}
      />

      <div className="dashboard-main">
        <div className="dashboard-header">
          <div className="header-left">
            <div className="header-logo-group">
              <Shield size={22} className="header-sparkle" />
              <h1 className="dashboard-title">Active Recall</h1>
            </div>
          </div>
          <div className="header-right">
            <button
              className="recall-secondary-btn"
              onClick={() => navigate("/chat-with-pdf")}
            >
              <BookOpen size={15} />
              <span>AI Studio</span>
            </button>
          </div>
        </div>

        <div className="recall-workspace">
          {/* Controls Toolbar */}
          <div className="recall-toolbar">
            <div className="recall-control-group">
              <label htmlFor="recall-source-select" className="recall-label">
                Source Material
              </label>
              <select
                id="recall-source-select"
                className="recall-select"
                value={selectedSourceId}
                onChange={(e) => setSelectedSourceId(e.target.value)}
              >
                <option value="">All Uploaded Sources</option>
                {sources.map((src) => {
                  const id = src.source_id || src._id || src.id;
                  const label = src.source_name || src.originalName || src.name || src.title || "Untitled";
                  return (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  );
                })}
              </select>
            </div>

            <div className="recall-control-group recall-count-group">
              <label htmlFor="recall-count-select" className="recall-label">
                Deck Size
              </label>
              <select
                id="recall-count-select"
                className="recall-select"
                value={cardCount}
                onChange={(e) => setCardCount(Number(e.target.value))}
              >
                <option value={5}>5 cards</option>
                <option value={8}>8 cards</option>
                <option value={10}>10 cards</option>
              </select>
            </div>

            <button
              className="recall-generate-btn"
              onClick={handleGenerate}
              disabled={generating || sources.length === 0}
            >
              {generating ? (
                <>
                  <Loader2 size={16} className="spin" />
                  <span>Generating Deck...</span>
                </>
              ) : (
                <>
                  <Sparkles size={16} />
                  <span>Generate Flashcards</span>
                </>
              )}
            </button>
          </div>

          {errorMsg && <div className="recall-error-banner">{errorMsg}</div>}

          {/* Progress Strip */}
          {!loading && cards.length > 0 && !sessionComplete && (
            <div className="recall-progress-wrap">
              <div className="recall-progress-meta">
                <span>
                  Card {currentIndex + 1} of {cards.length}
                </span>
                <span>{dueCount} due today · {totalCards} total in deck</span>
              </div>
              <div className="recall-progress-track">
                <div className="recall-progress-fill" style={{ width: `${progressPct}%` }} />
              </div>
            </div>
          )}

          {/* Main Stage */}
          {loading ? (
            <div className="recall-empty-card">
              <Loader2 size={28} className="spin" />
              <p>Loading your spaced-repetition deck...</p>
            </div>
          ) : sources.length === 0 ? (
            <div className="recall-empty-card">
              <div className="recall-empty-icon">
                <Layers size={30} />
              </div>
              <h2>Upload a source to start Active Recall</h2>
              <p>
                Add a PDF or YouTube lecture in AI Studio first, then generate grounded flashcards
                with spaced-repetition scheduling.
              </p>
              <button
                className="recall-generate-btn"
                onClick={() => navigate("/chat-with-pdf")}
              >
                Open AI Studio →
              </button>
            </div>
          ) : sessionComplete ? (
            <div className="recall-summary-card">
              <div className="recall-summary-icon">
                <CheckCircle2 size={36} />
              </div>
              <h2>Session Complete</h2>
              <p className="recall-summary-sub">
                Great active recall session! Next review intervals have been updated automatically.
              </p>

              <div className="recall-summary-metrics">
                <div className="recall-summary-stat">
                  <span className="stat-num">{sessionStats.reviewed}</span>
                  <span className="stat-lbl">Reviewed</span>
                </div>
                <div className="recall-summary-stat">
                  <span className="stat-num">
                    {sessionStats.reviewed > 0
                      ? Math.round((sessionStats.recalled / sessionStats.reviewed) * 100)
                      : 0}
                    %
                  </span>
                  <span className="stat-lbl">Accuracy</span>
                </div>
                <div className="recall-summary-stat">
                  <span className="stat-num">{sessionStats.again}</span>
                  <span className="stat-lbl">Needs Review</span>
                </div>
              </div>

              <div className="recall-summary-actions">
                <button
                  className="recall-secondary-btn"
                  onClick={() => loadDeck(selectedSourceId, true)}
                >
                  <RotateCcw size={15} />
                  <span>Practice All Cards</span>
                </button>
                <button className="recall-generate-btn" onClick={handleGenerate} disabled={generating}>
                  <Sparkles size={15} />
                  <span>Generate Fresh Cards</span>
                </button>
              </div>
            </div>
          ) : cards.length === 0 ? (
            <div className="recall-empty-card">
              <div className="recall-empty-icon">
                <Layers size={30} />
              </div>
              <h2>
                {totalCards > 0 ? "All caught up for today!" : "No flashcards generated yet"}
              </h2>
              <p>
                {totalCards > 0
                  ? `You have ${totalCards} card${totalCards !== 1 ? "s" : ""} scheduled for later review. You can practice all cards now or generate a new batch.`
                  : "Generate a grounded flashcard deck from your uploaded sources to test recall with SM-2 spaced repetition."}
              </p>
              <div className="recall-summary-actions">
                {totalCards > 0 && (
                  <button
                    className="recall-secondary-btn"
                    onClick={() => loadDeck(selectedSourceId, true)}
                  >
                    <RotateCcw size={15} />
                    <span>Review All {totalCards} Cards</span>
                  </button>
                )}
                <button
                  className="recall-generate-btn"
                  onClick={handleGenerate}
                  disabled={generating}
                >
                  <Sparkles size={15} />
                  <span>Generate {cardCount} Flashcards</span>
                </button>
              </div>
            </div>
          ) : (
            activeCard && (
              <div className="recall-deck-stage">
                <div
                  className={`flashcard-surface ${isFlipped ? "is-revealed" : ""}`}
                  onClick={() => {
                    if (!isFlipped) setIsFlipped(true);
                  }}
                >
                  <div className="flashcard-side-badge">
                    {isFlipped ? "Answer & Evidence" : "Question"}
                  </div>

                  <div className="flashcard-question">{activeCard.question}</div>

                  {isFlipped ? (
                    <div className="flashcard-answer-block">
                      <div className="flashcard-divider" />
                      <p className="flashcard-answer">{activeCard.answer}</p>
                      <div className="flashcard-citation-row">
                        <span className="flashcard-citation-pill" title={activeCard.citation}>
                          <FileText size={12} />
                          <span>{formatCitationBadge(activeCard.citation)}</span>
                        </span>
                        <span className="flashcard-interval-hint">
                          Interval: {activeCard.interval_days}d · Rep {activeCard.repetitions}
                        </span>
                      </div>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="reveal-answer-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        setIsFlipped(true);
                      }}
                    >
                      <Eye size={16} />
                      <span>Reveal Answer</span>
                    </button>
                  )}
                </div>

                {isFlipped && (
                  <div className="recall-rating-bar">
                    <button
                      className="rating-btn rating-again"
                      disabled={submittingReview}
                      onClick={() => handleRateCard("again")}
                    >
                      <span className="rating-title">Again</span>
                      <span className="rating-sub">1d · Reset</span>
                    </button>
                    <button
                      className="rating-btn rating-hard"
                      disabled={submittingReview}
                      onClick={() => handleRateCard("hard")}
                    >
                      <span className="rating-title">Hard</span>
                      <span className="rating-sub">Shorter</span>
                    </button>
                    <button
                      className="rating-btn rating-good"
                      disabled={submittingReview}
                      onClick={() => handleRateCard("good")}
                    >
                      <span className="rating-title">Good</span>
                      <span className="rating-sub">Standard</span>
                    </button>
                    <button
                      className="rating-btn rating-easy"
                      disabled={submittingReview}
                      onClick={() => handleRateCard("easy")}
                    >
                      <span className="rating-title">Easy</span>
                      <span className="rating-sub">Boost</span>
                    </button>
                  </div>
                )}
              </div>
            )
          )}
        </div>
      </div>

      <CreateStudyPlanModal
        isOpen={isPlanModalOpen}
        onClose={() => setIsPlanModalOpen(false)}
        onSubmit={() => {
          setIsPlanModalOpen(false);
          navigate("/dashboard");
        }}
      />
    </div>
  );
}

