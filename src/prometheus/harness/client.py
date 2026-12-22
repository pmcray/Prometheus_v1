"""Thin client for the vLLM OpenAI-compatible endpoint.

Wraps the `openai` package (which must be installed at runtime, not a declared
dependency of the core library).  All network I/O is in this module; the rest
of the harness is network-free and fully unit-testable.

Usage::

    client = ModelClient(base_url="http://localhost:8000/v1", model_id="Qwen/Qwen3-8B")
    reply = client.chat([{"role": "user", "content": "Hello"}])
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

# openai is a runtime dependency installed on Colab; import lazily so tests
# can mock it without the package being present.
_openai_module: Any = None


def _openai():
    global _openai_module
    if _openai_module is None:
        try:
            import openai as _mod
            _openai_module = _mod
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required to use ModelClient. "
                "Install it with:  pip install openai>=1.0"
            ) from exc
    return _openai_module


class ModelClientError(RuntimeError):
    """Raised when the model server returns an error or an unparseable reply."""


class ModelClient:
    """A minimal wrapper around the OpenAI chat-completions API as exposed by vLLM.

    Args:
        base_url:    The root of the vLLM OpenAI-compatible server,
                     e.g. ``"http://localhost:8000/v1"``.
        model_id:    The Hugging Face model identifier that vLLM was started
                     with, e.g. ``"Qwen/Qwen3-8B"``.
        api_key:     Passed verbatim to the openai client.  vLLM accepts any
                     non-empty string (default ``"EMPTY"``).
        temperature: Sampling temperature (default 0.0 for deterministic runs).
        max_tokens:  Maximum tokens to generate per call.
        timeout:     HTTP timeout in seconds.
        extra_body:  Additional vLLM-specific parameters forwarded via
                     ``extra_body`` (e.g. ``{"enable_thinking": False}``).
    """

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_retries: int = 2,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.extra_body = extra_body or {}
        self._api_key = api_key
        self._cached_client: Any = None
        self._client_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self.last_health_error: str | None = None
        self.last_usage: dict[str, int] | None = None
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_calls: int = 0
        self.total_wall_s: float = 0.0

    def usage_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe cumulative snapshot of token & latency usage."""
        with self._usage_lock:
            return {
                "calls": self.total_calls,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "wall_s": round(self.total_wall_s, 4),
            }

    def _client(self):
        if self._cached_client is None:
            with self._client_lock:
                if self._cached_client is None:
                    openai = _openai()
                    self._cached_client = openai.OpenAI(
                        base_url=self.base_url,
                        api_key=self._api_key,
                        timeout=self.timeout,
                        max_retries=self.max_retries,
                    )
        return self._cached_client

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Send *messages* to the model and return the assistant reply text.

        Args:
            messages: OpenAI-format message list, e.g.
                      ``[{"role": "system", "content": "..."}, ...]``.
            **kwargs: Override instance defaults for this call only
                      (``temperature``, ``max_tokens``, ``extra_body``).

        Returns:
            The assistant message content as a plain string.

        Raises:
            ModelClientError: On API errors or unexpected response shapes.
        """
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        extra_body = {**self.extra_body, **kwargs.get("extra_body", {})}

        t0 = time.perf_counter()
        try:
            resp = self._client().chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **({"extra_body": extra_body} if extra_body else {}),
            )
        except Exception as exc:
            raise ModelClientError(f"vLLM API call failed: {exc}") from exc
        elapsed = time.perf_counter() - t0

        usage_obj = getattr(resp, "usage", None)
        p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0) if usage_obj is not None else 0
        c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0) if usage_obj is not None else 0
        with self._usage_lock:
            self.last_usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            }
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok
            self.total_calls += 1
            self.total_wall_s += elapsed

        try:
            content = resp.choices[0].message.content
        except (AttributeError, IndexError) as exc:
            raise ModelClientError(f"Unexpected response shape: {exc}") from exc

        if content is None:
            raise ModelClientError("Model returned null content (possible refusal or error)")
        return content

    def chat_json(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        """Like :meth:`chat` but parse the reply as JSON.

        Strips ``<think>…</think>`` blocks and markdown code fences before parsing.

        Raises:
            ModelClientError: If the reply is not valid JSON.
        """
        raw = self.chat(messages, **kwargs)
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        # Strip optional markdown code block
        if text.startswith("```"):
            lines = text.splitlines()
            inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            text = "\n".join(inner).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as err:
            # Fallback: extract first top-level JSON object if surrounded by prose
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass
            raise ModelClientError(
                f"Model reply is not valid JSON\n--- raw reply ---\n{raw[:500]}"
            ) from err

    def health_check(self) -> bool:
        """Return True if the server is reachable and serving ``self.model_id``.

        Populates ``self.last_health_error`` with a diagnostic reason whenever
        returning ``False`` so callers can surface actionable errors.
        """
        self.last_health_error = None
        try:
            models = self._client().models.list()
            data = getattr(models, "data", None)
            if data is not None:
                ids = {getattr(m, "id", None) for m in data if getattr(m, "id", None)}
                if self.model_id in ids:
                    return True
                if ids:
                    self.last_health_error = (
                        f"server reachable at {self.base_url} but serving {sorted(ids)}, "
                        f"expected {self.model_id!r}"
                    )
                    return False
        except Exception as exc:
            self.last_health_error = f"{type(exc).__name__}: {exc}"
            return False
        try:
            self.chat([{"role": "user", "content": "ping"}], max_tokens=16)
            return True
        except ModelClientError as exc:
            self.last_health_error = str(exc)
            return False

    def detect_max_model_len(self) -> int | None:
        """Query vLLM ``/v1/models`` for the served ``max_model_len`` if available."""
        try:
            models = self._client().models.list()
            data = getattr(models, "data", None) or []
            for m in data:
                if getattr(m, "id", None) == self.model_id:
                    mml = getattr(m, "max_model_len", None)
                    if isinstance(mml, int) and mml > 0:
                        return mml
        except Exception:
            return None
        return None
