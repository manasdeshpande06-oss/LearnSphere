"use client";

import { useState, useEffect } from "react";
import { BrainCircuit, Loader2 } from "lucide-react";
import { useNavigate } from "react-router-dom";
import axios from "axios";
import StudyMaterialCard from "./StudyMaterialCard";
import { API_BASE_URL, getAuthToken } from "../../Chatpdf/api";
import "./StudyMaterialSection.css";

export default function StudyMaterialSection({ refreshKey = 0, onCreateNew }) {
  const [materials, setMaterials] = useState([]);
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  const fetchMaterials = async () => {
    try {
      setLoading(true);
      const token = getAuthToken();

      if (!token) {
        setLoading(false);
        return;
      }

      const res = await axios.get(`${API_BASE_URL}/study/my-materials`, {
        headers: { Authorization: `Bearer ${token}` },
      });

      const formatted = (Array.isArray(res.data) ? res.data : []).map((item) => ({
        id: item._id || item.id,
        title: item.title,
        icon: "📚",
        status: `${item.totalChapters || item.output?.courseOutline?.length || 0} chapters`,
        subject: item.subject,
        goal: item.goal,
      }));

      setMaterials(formatted);
    } catch (err) {
      console.error("Error fetching study materials:", err);
      setMaterials([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchMaterials();
  }, [refreshKey]);

  const handleDelete = async (id) => {
    try {
      const token = getAuthToken();
      if (token) {
        await axios.delete(`${API_BASE_URL}/study/${id}`, {
          headers: { Authorization: `Bearer ${token}` },
        });
      }
      setMaterials((prev) => prev.filter((m) => m.id !== id));
    } catch (err) {
      console.error("Error deleting study plan:", err);
    }
  };

  return (
    <section className="study-material-section">
      <div className="section-header">
        <div className="section-title-group">
          <h2>Your Study Material</h2>
          <span className="material-count">{materials.length} items</span>
        </div>
        <button
          className="ai-studio-btn"
          onClick={() => navigate("/chat-with-pdf")}
        >
          <BrainCircuit size={18} />
          AI Studio
        </button>
      </div>

      {loading ? (
        <div className="loading-state">
          <Loader2 size={24} className="spin-icon" />
          <p>Loading your materials...</p>
        </div>
      ) : (
        <div className="materials-grid">
          {materials.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">📄</div>
              <h3>No study materials yet</h3>
              <p>Create your first personalized study plan to get started!</p>
              {onCreateNew && (
                <button
                  className="ai-studio-btn"
                  style={{ marginTop: "0.75rem" }}
                  onClick={onCreateNew}
                >
                  + Create Study Plan
                </button>
              )}
            </div>
          ) : (
            materials.map((material) => (
              <StudyMaterialCard
                key={material.id}
                material={material}
                onDelete={() => handleDelete(material.id)}
              />
            ))
          )}
        </div>
      )}
    </section>
  );
}
