export const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000/api";

export const TOKEN_STORAGE_KEY = "learnsphere_token";
export const USER_STORAGE_KEY = "learnsphere_user";

export function getAuthToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function setAuthSession(token, user) {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  }
  if (user) {
    localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
  }
}

export function clearAuthSession() {
  localStorage.removeItem(TOKEN_STORAGE_KEY);
  localStorage.removeItem(USER_STORAGE_KEY);
}

export async function apiFetch(path, options = {}, { redirectOnUnauthorized = true } = {}) {
  const token = getAuthToken();
  const headers = new Headers(options.headers || {});

  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers,
  });

  if (response.status === 401) {
    clearAuthSession();
    if (redirectOnUnauthorized && typeof window !== "undefined" && window.location.pathname !== "/getstarted") {
      window.location.assign("/getstarted");
    }
  }

  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json().catch(() => ({}))
    : await response.text().catch(() => "");

  if (!response.ok) {
    const message =
      (typeof data === "object" && data?.detail) ||
      (typeof data === "string" && data) ||
      `Request failed with status ${response.status}`;
    const err = new Error(message);
    err.status = response.status;
    err.data = data;
    throw err;
  }

  return data;
}

export async function registerUser(email, password) {
  return apiFetch(
    "/auth/register",
    {
      method: "POST",
      body: JSON.stringify({ email, password }),
    },
    { redirectOnUnauthorized: false }
  );
}

export async function loginUser(email, password) {
  return apiFetch(
    "/auth/login",
    {
      method: "POST",
      body: JSON.stringify({ email, password }),
    },
    { redirectOnUnauthorized: false }
  );
}

export async function demoLogin() {
  return apiFetch(
    "/auth/demo",
    {
      method: "POST",
    },
    { redirectOnUnauthorized: false }
  );
}

export async function fetchCurrentUser() {
  return apiFetch("/auth/me", { method: "GET" }, { redirectOnUnauthorized: false });
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append("file", file);
  return apiFetch("/ingest/pdf", {
    method: "POST",
    body: formData,
  });
}

export async function ingestYoutube(url) {
  return apiFetch("/ingest/youtube", {
    method: "POST",
    body: JSON.stringify({ url }),
  });
}

export async function listDocuments() {
  return apiFetch("/ingest/documents", { method: "GET" });
}

export async function queryRag(query, sourceId = null) {
  return apiFetch("/query", {
    method: "POST",
    body: JSON.stringify({ query, source_id: sourceId }),
  });
}

export async function generateRecall(sourceId, numQuestions = 5) {
  return apiFetch("/recall/generate", {
    method: "POST",
    body: JSON.stringify({ source_id: sourceId, num_questions: numQuestions }),
  });
}

export async function gradeRecall({
  sourceId,
  question,
  userAnswer,
  expectedAnswer,
  questionType = "short_answer",
}) {
  return apiFetch("/recall/grade", {
    method: "POST",
    body: JSON.stringify({
      source_id: sourceId,
      question,
      user_answer: userAnswer,
      expected_answer: expectedAnswer,
      question_type: questionType,
    }),
  });
}
