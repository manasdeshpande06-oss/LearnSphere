function resolveApiBaseUrl() {
  let raw = (import.meta.env.VITE_API_URL || "http://localhost:8000/api").trim().replace(/\/+$/, "");
  if (
    typeof window !== "undefined" &&
    window.location.protocol === "https:" &&
    raw.startsWith("http://") &&
    !raw.includes("localhost") &&
    !raw.includes("127.0.0.1")
  ) {
    // Avoid 301/302 http->https redirects downgrading POST requests into GET (405).
    raw = `https://${raw.slice("http://".length)}`;
  }
  return raw;
}

export const API_BASE_URL = resolveApiBaseUrl();
export const API_ORIGIN = API_BASE_URL.replace(/\/api\/?$/, "");
export const IS_PROD_API_MISCONFIGURED = Boolean(import.meta.env.PROD && !import.meta.env.VITE_API_URL);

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

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    });
  } catch (networkErr) {
    const err = new Error(
      "Unable to reach the server. Please check your connection and try again."
    );
    err.status = 0;
    err.cause = networkErr;
    throw err;
  }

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

export async function queryRagStream(
  query,
  sourceId = null,
  { onStatus, onToken, onDone, signal } = {}
) {
  const token = getAuthToken();
  const headers = new Headers({ "Content-Type": "application/json" });
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/query/stream`, {
      method: "POST",
      headers,
      body: JSON.stringify({ query, source_id: sourceId }),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError" || signal?.aborted) {
      throw err;
    }
    const fallback = await queryRag(query, sourceId);
    if (fallback.answer) onToken?.(fallback.answer);
    onDone?.(fallback);
    return fallback;
  }

  if (response.status === 401) {
    clearAuthSession();
    if (typeof window !== "undefined" && window.location.pathname !== "/getstarted") {
      window.location.assign("/getstarted");
    }
    throw new Error("Unauthorized");
  }

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const message = data?.detail || `Request failed with status ${response.status}`;
    const err = new Error(message);
    err.status = response.status;
    throw err;
  }

  if (!response.body || typeof response.body.getReader !== "function") {
    const fallback = await queryRag(query, sourceId);
    if (fallback.answer) onToken?.(fallback.answer);
    onDone?.(fallback);
    return fallback;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let fullAnswer = "";
  let finalMeta = { citations: [], refused: false, cache_hit: false };
  let doneEmitted = false;

  const processLine = (rawLine) => {
    const line = rawLine.trim();
    if (!line.startsWith("data:")) return;
    const payloadStr = line.slice(5).trim();
    if (!payloadStr) return;

    const evt = JSON.parse(payloadStr);
    if (evt.type === "status") {
      onStatus?.(evt.content || "");
    } else if (evt.type === "token") {
      const content = evt.content || "";
      fullAnswer += content;
      onToken?.(content);
    } else if (evt.type === "done") {
      finalMeta = {
        citations: Array.isArray(evt.citations) ? evt.citations : [],
        refused: Boolean(evt.refused),
        cache_hit: Boolean(evt.cache_hit),
      };
      doneEmitted = true;
      onDone?.(finalMeta);
    } else if (evt.type === "error") {
      throw new Error(evt.detail || "Streaming failed");
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      processLine(line);
    }
  }

  buffer += decoder.decode();
  if (buffer.trim()) {
    for (const line of buffer.split("\n")) {
      processLine(line);
    }
  }

  if (!doneEmitted) {
    onDone?.(finalMeta);
  }

  return { answer: fullAnswer, ...finalMeta };
}

export async function generateRecall(sourceId, numQuestions = 5) {
  return apiFetch("/recall/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_id: sourceId,
      question,
      user_answer: userAnswer,
      expected_answer: expectedAnswer,
      question_type: questionType,
    }),
  });
}

export async function generateFlashcards(sourceId = null, count = 5) {
  return apiFetch("/recall/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_id: sourceId || null,
      count,
      mode: "flashcards",
    }),
  });
}

export async function getDueFlashcards(sourceId = null, includeAll = false) {
  const params = new URLSearchParams();
  if (sourceId) params.set("source_id", sourceId);
  if (includeAll) params.set("include_all", "true");
  const qs = params.toString();
  return apiFetch(`/recall/due${qs ? `?${qs}` : ""}`);
}

export async function reviewFlashcard(cardId, confidence) {
  return apiFetch("/recall/review", {
    method: "POST",
    body: JSON.stringify({ card_id: cardId, confidence }),
  });
}

export async function getDashboardInsights() {
  return apiFetch("/dashboard/insights");
}
