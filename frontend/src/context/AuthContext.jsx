import React, { useContext, useState, useEffect, useCallback } from "react";
import {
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

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => getAuthToken());
  const [currentUser, setCurrentUser] = useState(() => readStoredUser());
  const [loading, setLoading] = useState(() => Boolean(getAuthToken()));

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
    let active = true;
    const existingToken = getAuthToken();
    if (!existingToken) {
      setLoading(false);
      return;
    }

    fetchCurrentUser()
      .then((profile) => {
        if (!active) return;
        setAuthSession(existingToken, profile);
        setCurrentUser(profile);
      })
      .catch(() => {
        if (!active) return;
        logout();
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [logout]);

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

  return <AuthContext.Provider value={value}>{!loading && children}</AuthContext.Provider>;
}
