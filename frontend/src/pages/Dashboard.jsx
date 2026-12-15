"use client";

import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { Settings, Bell, Sparkles } from "lucide-react";
import Sidebar from "../components/Dashboard/Sidebar";
import WelcomeBanner from "../components/Dashboard/WelcomeBanner";
import StudyMaterialSection from "../components/Dashboard/StudyMaterialSection";
import StudyAnalytics from "../components/Dashboard/StudyAnalytics";
import CreateStudyPlanModal from "../components/Dashboard/CreateStudyPlanModal";
import { useCredits } from "../context/CreditsContext";
import { useAuth } from "../context/AuthContext";
import "./Dashboard.css";

export default function Dashboard() {
  const navigate = useNavigate();
  const { usedCredits, availableCredits, totalCredits } = useCredits();
  const { currentUser, userLoggedIn } = useAuth();
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [statusNotice, setStatusNotice] = useState("");
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  useEffect(() => {
    if (!userLoggedIn) {
      navigate("/getstarted");
    }
  }, [userLoggedIn, navigate]);

  const handlePlanCreated = () => {
    setRefreshKey((k) => k + 1);
    setStatusNotice("Study plan created and added to Your Study Material.");
    setTimeout(() => setStatusNotice(""), 4000);
  };

  const userName = currentUser?.email?.split("@")[0] || "User";

  return (
    <div className={`dashboard-container ${mounted ? "loaded" : ""}`}>
      <Sidebar
        userName={userName}
        credits={availableCredits}
        totalCredits={totalCredits}
        usedCredits={usedCredits}
        onCreateNew={() => setIsModalOpen(true)}
      />

      <div className="dashboard-main">
        <div className="dashboard-header">
          <div className="header-left">
            <div className="header-logo-group">
              <Sparkles size={22} className="header-sparkle" />
              <h1 className="dashboard-title">LearnSphere</h1>
            </div>
          </div>
          <div className="header-right">
            <button
              className="icon-btn"
              id="notifications-btn"
              title="Notifications"
              onClick={() =>
                setStatusNotice((prev) =>
                  prev ? "" : "Study plan generator and AI Studio are ready."
                )
              }
            >
              <Bell size={18} />
            </button>
            <button
              className="icon-btn"
              id="settings-btn"
              title="Open AI Studio"
              onClick={() => navigate("/chat-with-pdf")}
            >
              <Settings size={18} />
            </button>
            <div className="user-avatar" title={currentUser?.email || userName}>
              {userName?.charAt(0).toUpperCase()}
            </div>
          </div>
        </div>

        <div className="dashboard-content">
          {statusNotice && (
            <div
              style={{
                padding: "0.75rem 1rem",
                marginBottom: "1rem",
                borderRadius: "8px",
                background: "#eef2ff",
                color: "#312e81",
                fontSize: "0.9rem",
                fontWeight: 500,
              }}
            >
              {statusNotice}
            </div>
          )}
          <WelcomeBanner userName={userName} />
          <StudyAnalytics />
          <StudyMaterialSection
            refreshKey={refreshKey}
            onCreateNew={() => setIsModalOpen(true)}
          />
        </div>
      </div>

      <CreateStudyPlanModal
        isOpen={isModalOpen}
        onClose={() => setIsModalOpen(false)}
        onSubmit={handlePlanCreated}
      />
    </div>
  );
}
