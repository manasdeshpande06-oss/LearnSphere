"use client";

import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  BarChart3,
  BrainCircuit,
  Clock,
  Layers,
  Loader2,
  MessageSquare,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { getDashboardInsights } from "../../Chatpdf/api";
import "./StudyAnalytics.css";

export default function StudyAnalytics() {
  const navigate = useNavigate();
  const [insights, setInsights] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const data = await getDashboardInsights();
        if (active) setInsights(data);
      } catch (err) {
        if (active) setError(err.message || "Unable to load study insights.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="analytics-container">
        <div className="analytics-header">
          <BarChart3 size={20} className="analytics-icon" />
          <h2 className="analytics-title">Your Study Insights</h2>
        </div>
        <div className="analytics-loading">
          <Loader2 size={20} className="spin" />
          <span>Loading live study insights...</span>
        </div>
      </div>
    );
  }

  if (error && !insights) {
    return (
      <div className="analytics-container">
        <div className="analytics-header">
          <BarChart3 size={20} className="analytics-icon" />
          <h2 className="analytics-title">Your Study Insights</h2>
        </div>
        <div className="analytics-empty">
          <p className="empty-title">Could not load insights</p>
          <p className="empty-desc">{error}</p>
        </div>
      </div>
    );
  }

  const totalSources = insights?.total_sources || 0;
  const totalQuestions = insights?.total_questions_asked || 0;
  const totalCards = insights?.total_cards_generated || 0;
  const cardsDue = insights?.cards_due_today || 0;
  const cardsMastered = insights?.cards_mastered || 0;
  const masteryPct = insights?.mastery_pct ?? 0;
  const accuracyPct = insights?.recall_accuracy_pct ?? 0;
  const totalReviews = insights?.total_reviews || 0;
  const recentActivity = Array.isArray(insights?.recent_activity) ? insights.recent_activity : [];
  const studyTip = insights?.study_tip || "";

  return (
    <div className="analytics-container">
      <div className="analytics-header analytics-header-spread">
        <div className="analytics-header-left">
          <BarChart3 size={20} className="analytics-icon" />
          <h2 className="analytics-title">Your Study Insights</h2>
        </div>
        {totalCards === 0 && (
          <button
            type="button"
            className="insights-cta-btn"
            onClick={() => navigate("/active-recall")}
          >
            <Sparkles size={14} />
            <span>Generate Flashcards</span>
          </button>
        )}
      </div>

      {/* Live Stat Cards */}
      <div className="stat-cards stat-cards-4">
        <div className="stat-card stat-score">
          <div className="stat-card-icon-wrapper stat-icon-trend">
            <TrendingUp size={18} />
          </div>
          <div className="stat-card-body">
            <p className="stat-card-label">Mastery</p>
            <p className="stat-card-value">{masteryPct}%</p>
            <p className="stat-card-sub">
              {cardsMastered} of {totalCards} mastered
            </p>
            <div className="score-bar-mini">
              <div className="score-bar-fill" style={{ width: `${masteryPct}%` }} />
            </div>
          </div>
        </div>

        <div className="stat-card stat-today">
          <div className="stat-card-icon-wrapper stat-icon-clock">
            <BrainCircuit size={18} />
          </div>
          <div className="stat-card-body">
            <p className="stat-card-label">Accuracy</p>
            <p className="stat-card-value">{accuracyPct}%</p>
            <p className="stat-card-sub">
              {totalReviews} review{totalReviews !== 1 ? "s" : ""} logged
            </p>
          </div>
        </div>

        <div
          className="stat-card stat-streak stat-card-clickable"
          onClick={() => navigate("/active-recall")}
          title="Open Active Recall Deck"
        >
          <div className="stat-card-icon-wrapper stat-icon-flame">
            <Clock size={18} />
          </div>
          <div className="stat-card-body">
            <p className="stat-card-label">Cards Due</p>
            <p className="stat-card-value">{cardsDue}</p>
            <p className="stat-card-sub">
              {totalCards > 0 ? "Click to review now" : "Create deck in Active Recall"}
            </p>
          </div>
        </div>

        <div
          className="stat-card stat-card-clickable"
          onClick={() => navigate("/chat-with-pdf")}
          title="Open AI Studio"
        >
          <div className="stat-card-icon-wrapper stat-icon-clock">
            <MessageSquare size={18} />
          </div>
          <div className="stat-card-body">
            <p className="stat-card-label">Questions Asked</p>
            <p className="stat-card-value">{totalQuestions}</p>
            <p className="stat-card-sub">
              Across {totalSources} source{totalSources !== 1 ? "s" : ""}
            </p>
          </div>
        </div>
      </div>

      {/* Empty Flashcards CTA Banner */}
      {totalCards === 0 && (
        <div className="insights-cta-banner">
          <div className="insights-cta-text">
            <Layers size={18} className="analytics-icon" />
            <span>
              {studyTip ||
                "Start spaced-repetition practice to track card mastery and retention accuracy."}
            </span>
          </div>
          <button
            type="button"
            className="insights-cta-btn"
            onClick={() => navigate("/active-recall")}
          >
            Open Active Recall →
          </button>
        </div>
      )}

      {totalCards > 0 && studyTip && (
        <div className="insights-tip-row">
          <Sparkles size={15} className="analytics-icon" />
          <span>{studyTip}</span>
        </div>
      )}

      {/* Recent Activity */}
      {recentActivity.length > 0 && (
        <div className="analytics-section activity-highlights">
          <h3 className="section-title">Recent Activity</h3>
          <div className="activity-badges">
            {recentActivity.map((item, idx) => (
              <div key={idx} className="activity-badge">
                {item.label}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
