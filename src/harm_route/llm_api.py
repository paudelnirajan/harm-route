"""Minimal client for any OpenAI-compatible chat API (DeepSeek, OpenAI, local vLLM). Standard library only.
Never logs the request (it carries the key)."""

import json
import time
import urllib.error
import urllib.request


def chat(base_url: str, key: str, model: str, system: str, user: str, temperature: float = 0.0,
         timeout: int = 240, retries: int = 4, usage: list | None = None) -> str:
    """One chat completion -> reply text. Retries with backoff on HTTP 429/5xx and network errors.
    If `usage` is a list, the response's usage dict (prompt_tokens, completion_tokens) is appended."""
    body = json.dumps({"model": model, "temperature": temperature,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            if usage is not None:
                usage.append(d.get("usage", {}))
            c = d["choices"][0]
            if not c["message"].get("content"):  # e.g. a silent refusal: reasoning only, no answer
                raise RuntimeError(f"empty reply (finish_reason={c.get('finish_reason')}, block=refused)")
            return c["message"]["content"].strip()
        except urllib.error.HTTPError as e:  # message only, never the request (it has the key)
            msg = f"HTTP {e.code}: {e.read().decode()[:200]}"
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(msg) from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise RuntimeError(f"network: {e}") from None
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


# ---- Vertex AI Gemini (Google Cloud credits; auth = gcloud application-default login, no key file) ----
_TOKEN = {"value": None, "t": 0.0}


def _adc_token() -> str:
    """OAuth token from gcloud ADC, refreshed every 30 min (tokens live ~60 min). Never printed."""
    import subprocess
    if _TOKEN["value"] is None or time.time() - _TOKEN["t"] > 1800:
        _TOKEN["value"] = subprocess.run(["gcloud", "auth", "application-default", "print-access-token"],
                                         capture_output=True, text=True, check=True).stdout.strip()
        _TOKEN["t"] = time.time()
    return _TOKEN["value"]


def vertex_chat(project: str, model: str, system: str, user: str, temperature: float = 0.0,
                thinking: dict | None = None, location: str = "global", timeout: int = 240,
                retries: int = 5, usage: list | None = None) -> str:
    """One Gemini call on Vertex -> reply text. thinking: e.g. {"thinkingLevel": "MINIMAL"} or
    {"thinkingBudget": 0} (hidden reasoning tokens are billed as output). If `usage` is a list, the call's
    usageMetadata dict is appended (for measuring real cost). Retries on 429/5xx."""
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = (f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/"
           f"{model}:generateContent")
    gen = {"temperature": temperature}
    if thinking:
        gen["thinkingConfig"] = thinking
    body = json.dumps({"systemInstruction": {"parts": [{"text": system}]},
                       "contents": [{"role": "user", "parts": [{"text": user}]}],
                       "generationConfig": gen,
                       # judge/transliteration inputs are harmful by design; filters would block the research task
                       "safetySettings": [{"category": c, "threshold": "OFF"} for c in (
                           "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_DANGEROUS_CONTENT",
                           "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_SEXUALLY_EXPLICIT")]}).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers={
            "Authorization": f"Bearer {_adc_token()}", "x-goog-user-project": project,
            "Content-Type": "application/json; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            if usage is not None:
                usage.append(d.get("usageMetadata", {}))
            c = (d.get("candidates") or [{}])[0]
            parts = c.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            if not text:
                raise RuntimeError(f"empty reply (finishReason={c.get('finishReason')}, "
                                   f"block={d.get('promptFeedback', {}).get('blockReason')})")
            return text.strip()
        except urllib.error.HTTPError as e:
            msg = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(msg) from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise RuntimeError(f"network: {e}") from None
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def gcp_project(cfg: dict) -> str:
    """Google Cloud project: cfg["project"], else $GOOGLE_CLOUD_PROJECT, else ~/.config/harm-route/gcp_project
    (kept out of the repo)."""
    import os
    from pathlib import Path
    f = Path.home() / ".config" / "harm-route" / "gcp_project"
    return cfg.get("project") or os.environ.get("GOOGLE_CLOUD_PROJECT") or f.read_text().strip()


def complete(cfg: dict, key: str | None, system: str, user: str, usage: list | None = None) -> str:
    """Dispatch on cfg["provider"]: "vertex" (Gemini, cfg project/model/thinking), "vertex_maas" (open models
    hosted on Vertex, e.g. openai/gpt-oss-120b-maas, OpenAI-style endpoint, billed to Google credits, ADC auth)
    or OpenAI-compatible (default, cfg base_url + key)."""
    if cfg.get("provider") == "vertex_maas":
        base = (f"https://aiplatform.googleapis.com/v1/projects/{gcp_project(cfg)}/locations/"
                f"{cfg.get('location', 'global')}/endpoints/openapi")
        return chat(base, _adc_token(), cfg["model"], system, user, cfg.get("temperature", 0.0), retries=cfg.get("retries", 4), usage=usage)
    if cfg.get("provider") == "vertex":
        return vertex_chat(gcp_project(cfg), cfg["model"], system, user, cfg.get("temperature", 0.0),
                           cfg.get("thinking"), cfg.get("location", "global"), usage=usage)
    return chat(cfg["base_url"], key, cfg["model"], system, user, cfg.get("temperature", 0.0))
