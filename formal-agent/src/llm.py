"""LLM access layer: OpenAI-compatible chat via stdlib urllib.

- Endpoint and API key come from OPENAI_BASE_URL / OPENAI_API_KEY.
- Timeout 30 s with one retry; on error the deterministic hot path handles
  the slot and no exception escapes this module.
- Guards: at most 400 calls per scenario, pause below 600 s wall-clock
  reserve, and a 4-failure circuit breaker.
- MODEL_PROVIDER=deterministic or a missing base URL disables network calls
  and returns None.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

TIMEOUT_SECONDS = 30.0  # allow headroom for reasoning models
WALLCLOCK_RESERVE = 600.0  # reserve under which deterministic fallback runs
MAX_CONSECUTIVE_FAILURES = 4  # circuit breaker threshold


class LlmClient:
    def __init__(self, log=None):
        self.log = log
        self.base_url = str(os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
        self.api_key = str(os.environ.get("OPENAI_API_KEY", ""))
        self.model = str(os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
        provider = str(os.environ.get("MODEL_PROVIDER", "")).lower()
        # Deterministic mode or missing endpoint: never touch the network.
        self.enabled = provider != "deterministic" and bool(self.base_url) and bool(self.api_key)
        self.wallclock_budget = 7200.0  # overwritten by initialize()
        self._started = time.monotonic()
        self.calls = 0            # completed chat calls
        self.failures = 0         # calls that produced nothing
        self.disabled_by_budget = False
        self.disabled_by_clock = False
        self.disabled_by_breaker = False
        self._consecutive_failures = 0

    def remaining_seconds(self) -> float:
        """Remaining wall-clock budget from initialize."""
        return self.wallclock_budget - (time.monotonic() - self._started)

    def allow_call(self) -> bool:
        if self.calls >= 400:  # hard call cap per scenario
            if not self.disabled_by_budget and self.log:
                self.log(f"llm: call budget (400) reached, model layer off")
            self.disabled_by_budget = True
            return False
        if self.remaining_seconds() < WALLCLOCK_RESERVE:  # reserve check
            if not self.disabled_by_clock and self.log:
                self.log(f"llm: wall-clock reserve <{WALLCLOCK_RESERVE:.0f}s, "
                         "model layer off")
            self.disabled_by_clock = True
            return False
        if self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            if not self.disabled_by_breaker and self.log:
                self.log(f"llm: {MAX_CONSECUTIVE_FAILURES} consecutive failures, "
                         "model layer off (deterministic fallback)")
            self.disabled_by_breaker = True  # relay unstable: stop retrying
            return False
        return True

    def _record(self, ok: bool) -> None:
        self._consecutive_failures = 0 if ok else self._consecutive_failures + 1

    def chat(self, system: str, user: str, max_tokens: int = 200) -> dict | None:
        """One chat completion; parsed JSON object or None. Never raises."""
        if not self.enabled:
            return None
        if not self.allow_call():
            return None
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.api_key}"}
        payload = None
        for attempt in (1, 2):  # one retry after a failure
            self.calls += 1
            try:
                request = urllib.request.Request(
                    self.base_url + "/chat/completions", data=body, headers=headers)
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except (OSError, ValueError, urllib.error.URLError,
                    urllib.error.HTTPError, KeyError) as exc:
                if self.log:
                    self.log(f"llm: attempt {attempt} failed: {type(exc).__name__}")
                payload = None
        if payload is None:
            self.failures += 1
            self._record(False)
            return None
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            if self.log:
                self.log(f"llm: malformed envelope: {type(exc).__name__}")
            self.failures += 1
            self._record(False)
            return None
        # Strip optional markdown fences; models often wrap JSON in ``` blocks.
        text = str(content).strip()
        if text.startswith("```"):
            text = text.strip("`").strip()
            if text.startswith("json"):
                text = text[4:].strip()
        try:
            obj = json.loads(text)
        except ValueError as exc:
            if self.log:
                self.log(f"llm: unparsable reply: {type(exc).__name__}")
            self.failures += 1
            self._record(False)
            return None
        self._record(True)
        return obj if isinstance(obj, dict) else None
