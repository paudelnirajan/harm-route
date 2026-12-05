"""Minimal client for any OpenAI-compatible chat API (DeepSeek, OpenAI, local vLLM). Standard library only.
Never logs the request (it carries the key)."""

import json
import time
import urllib.error
import urllib.request


def chat(base_url: str, key: str, model: str, system: str, user: str, temperature: float = 0.0,
         timeout: int = 240, retries: int = 4) -> str:
    """One chat completion -> reply text. Retries with backoff on HTTP 429/5xx and network errors."""
    body = json.dumps({"model": model, "temperature": temperature,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:  # message only, never the request (it has the key)
            msg = f"HTTP {e.code}: {e.read().decode()[:200]}"
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(msg) from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise RuntimeError(f"network: {e}") from None
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")
