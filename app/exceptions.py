"""Custom domain exceptions for LearnSphere AI."""


class LLMServiceError(RuntimeError):
    """Raised when the LLM or embedding provider is misconfigured or unavailable."""

