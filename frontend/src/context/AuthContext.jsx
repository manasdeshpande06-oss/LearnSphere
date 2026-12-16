import React, { useContext, useState, useEffect, useCallback } from "react";
import {
  API_ORIGIN,
  IS_PROD_API_MISCONFIGURED,
  clearAuthSession,
  demoLogin as demoLoginApi,
  fetchCurrentUser,
  getAuthToken,
  getStoredUser as readStoredUser,
  loginUser,
  registerUser,
  setAuthSession,
} from "../Chatpdf/api";

const AuthContext = React.createContext();

export function useAuth() {
  return useContext(AuthContext);
}

export function getStoredToken() {
  return getAuthToken();
}

export function getStoredUser() {
  return readStoredUser();
}

const POLL_INTERVAL_MS = 3000;
const MAX_WAKE_ATTEMPTS = 30; // ~90 seconds

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => getAuthToken());
  const [currentUser, setCurrentUser] = useState(() => readStoredUser());
  const [loading, setLoading] = useState(() => Boolean(getAuthToken()));
  const [serverUnavailable, setServerUnavailable] = useState(false);
  const [wakeTimedOut, setWakeTimedOut] = useState(false);
  const [retryTrigger, setRetryTrigger] = useState(0);

  const setSession = useCallback((accessToken, user) => {
    setAuthSession(accessToken, user);
    setToken(accessToken);
    setCurrentUser(user || null);
  }, []);

  const logout = useCallback(() => {
    clearAuthSession();
    setToken(null);
    setCurrentUser(null);
  }, []);

  useEffect(() => {
    if (IS_PROD_API_MISCONFIGURED) {
      setLoading(false);
      return;
    }

    let active = true;
    let pollTimer = null;
    const existingToken = getAuthToken();
    if (!existingToken) {
      setLoading(false);
      setServerUnavailable(false);
      return;
    }

    const verifySession = async () => {
      try {
        const profile = await fetchCurrentUser();
        if (!active) return;
        setAuthSession(existingToken, profile);
        setCurrentUser(profile);
        setServerUnavailable(false);
        setWakeTimedOut(false);
        setLoading(false);
      } catch (err) {
        if (!active) return;
        if (err?.status === 401) {
          logout();
          setServerUnavailable(false);
          setLoading(false);
          return;
        }
        // Network failure (status 0) or 5xx during Render cold start: keep token and poll /health
        setServerUnavailable(true);
        setWakeTimedOut(false);
        setLoading(false);

        let attempts = 0;
        const pollHealth = async () => {
          if (!active) return;
          attempts += 1;
          try {
            const res = await fetch(`${API_ORIGIN}/health`, { method: "GET" });
            if (res.ok) {
              await verifySession();
              return;
            }
          } catch {
            // Backend still waking up
          }

          if (!active) return;
          if (attempts >= MAX_WAKE_ATTEMPTS) {
            setWakeTimedOut(true);
            return;
          }
          pollTimer = window.setTimeout(pollHealth, POLL_INTERVAL_MS);
        };

        pollTimer = window.setTimeout(pollHealth, POLL_INTERVAL_MS);
      }
    };

    setLoading(true);
    verifySession();

    return () => {
      active = false;
      if (pollTimer) {
        window.clearTimeout(pollTimer);
      }
    };
  }, [logout, retryTrigger]);

  const login = useCallback(
    async (email, password) => {
      const data = await loginUser(email, password);
      setSession(data.access_token, data.user);
      return data;
    },
    [setSession]
  );

  const register = useCallback(
    async (email, password) => {
      const data = await registerUser(email, password);
      setSession(data.access_token, data.user);
      return data;
    },
    [setSession]
  );

  const loginDemo = useCallback(async () => {
    const data = await demoLoginApi();
    setSession(data.access_token, data.user);
    return data;
  }, [setSession]);

  const value = {
    token,
    currentUser,
    userLoggedIn: Boolean(token),
    loading,
    setSession,
    login,
    register,
    loginDemo,
    logout,
  };

  if (IS_PROD_API_MISCONFIGURED) {
    return (
      <AuthContext.Provider value={value}>
        <div
          style={{
            minHeight: "100vh",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            background: "var(--bg-base, #0b1120)",
            color: "var(--text-primary, #f8fafc)",
            padding: "1.5rem",
          }}
        >
          <div
            style={{
              maxWidth: "460px",
              padding: "1.75rem",
              borderRadius: "14px",
              background: "var(--bg-surface, rgba(15, 23, 42, 0.85))",
              border: "1px solid var(--border-subtle, rgba(148, 163, 184, 0.2))",
              textAlign: "center",
            }}
          >
            <h2 style={{ marginTop: 0, marginBottom: "0.75rem" }}>API Configuration Missing</h2>
            <p style={{ color: "var(--text-muted, #94a3b8)", lineHeight: 1.5, margin: 0 }}>
              <code>VITE_API_URL</code> is not configured for this production build. Set{" "}
              <code>VITE_API_URL</code> to your deployed backend URL (e.g.{" "}
              <code>https://your-api.onrender.com/api</code>) and redeploy.
            </p>
          </div>
        </div>
      </AuthContext.Provider>
    );
  }

  if (loading || serverUnavailable) {
    return (
      <AuthContext.Provider value={value}>
        <div
          style={{
            minHeight: "100vh",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            background: "var(--bg-base, #0b1120)",
            color: "var(--text-primary, #f8fafc)",
            padding: "1.5rem",
          }}
        >
          <div
            style={{
              maxWidth: "420px",
              width: "100%",
              padding: "1.75rem",
              borderRadius: "14px",
              background: "var(--bg-surface, rgba(15, 23, 42, 0.85))",
              border: "1px solid var(--border-subtle, rgba(148, 163, 184, 0.2))",
              textAlign: "center",
            }}
          >
            <h2 style={{ marginTop: 0, marginBottom: "0.6rem", fontSize: "1.2rem" }}>
              {wakeTimedOut ? "Server is still starting up" : "Waking up the server..."}
            </h2>
            <p style={{ color: "var(--text-muted, #94a3b8)", fontSize: "0.9rem", lineHeight: 1.5 }}>
              {wakeTimedOut
                ? "The backend did not respond within 90 seconds. Click Retry to check again."
                : "Connecting to LearnSphere AI backend. Cold starts on free-tier hosting can take up to a minute."}
            </p>
            {wakeTimedOut && (
              <button
                type="button"
                onClick={() => setRetryTrigger((c) => c + 1)}
                style={{
                  marginTop: "0.75rem",
                  padding: "0.6rem 1.25rem",
                  borderRadius: "10px",
                  border: "none",
                  background: "var(--accent-primary, #10b981)",
                  color: "#ffffff",
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                Retry
              </button>
            )}
          </div>
        </div>
      </AuthContext.Provider>
    );
  }

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
