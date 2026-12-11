"""LLM backend integration for generating contextual answers."""

from __future__ import annotations

import atexit
import json
import os
import re
import ssl
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Generator
from loguru import logger
import requests

from src.config import settings

_WIN_CA_BUNDLE_LOCK = threading.Lock()
_WIN_CA_BUNDLE_PATH: str | None = None


def _build_windows_ca_bundle() -> str | bool:
    """Create a cached PEM bundle combining certifi + Windows ROOT/CA stores on Windows."""
    global _WIN_CA_BUNDLE_PATH
    with _WIN_CA_BUNDLE_LOCK:
        if _WIN_CA_BUNDLE_PATH and Path(_WIN_CA_BUNDLE_PATH).exists():
            return _WIN_CA_BUNDLE_PATH
        if os.name != "nt" or not hasattr(ssl, "enum_certificates"):
            return True
        pem_chunks: list[str] = []
        try:
            import certifi

            pem_chunks.append(Path(certifi.where()).read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass
        for store_name in ("ROOT", "CA"):
            try:
                for cert_bytes, enc, _trust in ssl.enum_certificates(store_name):
                    if enc == "x509_asn":
                        pem_chunks.append(ssl.DER_cert_to_PEM_cert(cert_bytes))
            except Exception:
                continue
        if not pem_chunks:
            return True
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix="_prism_win_ca.pem", encoding="utf-8", delete=False
        )
        tmp.write("\n".join(pem_chunks))
        tmp.close()
        _WIN_CA_BUNDLE_PATH = tmp.name
        atexit.register(lambda p=tmp.name: Path(p).unlink(missing_ok=True))
        return _WIN_CA_BUNDLE_PATH


def _resolve_tls_verify() -> str | bool:
    """Resolve TLS CA verification target honoring REQUESTS_CA_BUNDLE / SSL_CERT_FILE."""
    for env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        val = os.environ.get(env_var)
        if val and Path(val).is_file():
            return val
    return _WIN_CA_BUNDLE_PATH if (_WIN_CA_BUNDLE_PATH and Path(_WIN_CA_BUNDLE_PATH).exists()) else True


class GeminiProviderError(RuntimeError):
    """Explicit non-quota error from Gemini API (e.g. invalid key, disabled API, bad request)."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


ERROR_RESPONSE_MARKERS: tuple[str, ...] = (
    "error: lm studio is not running",
    "error connecting to",
    "local llm timed out",
    "error: unexpected response from lm studio",
    "error querying gemini api:",
    "error generating response:",
)


def is_provider_error_text(text: str | None) -> bool:
    """Return True when a generator returned an inline error string instead of a grounded answer."""
    if not text or not isinstance(text, str):
        return False
    lowered = text.strip().lower()
    return any(marker in lowered for marker in ERROR_RESPONSE_MARKERS)


class BaseGenerator(ABC):
    """Abstract base class for LLM generation strategies."""

    def __init__(self) -> None:
        self.last_stream_status: str = "live"
        self.last_stream_fallback: bool = False
        self.last_stream_error: str | None = None

    def _reset_stream_state(self) -> None:
        """Clear per-stream fallback tracking flags before starting a new stream."""
        self.last_stream_status = "live"
        self.last_stream_fallback = False
        self.last_stream_error = None

    def _fallback_or_raise(
        self, query: str, context: str, exc: Exception, raise_on_error: bool
    ) -> Generator[str, None, None]:
        """Record stream failure metadata and either re-raise or yield extractive fallback."""
        self.last_stream_status = "degraded_extractive"
        self.last_stream_fallback = True
        self.last_stream_error = str(exc)
        if raise_on_error:
            raise exc
        yield from stream_extractive_answer(query, context)

    @abstractmethod
    def generate(self, query: str, context: str) -> str:
        """Generate an answer using the provided context.

        Args:
            query: The user query string.
            context: Formatted context blocks from the vector DB.

        Returns:
            The generated answer text.
        """
        pass

    def stream_generate(
        self, query: str, context: str = "", raise_on_error: bool = False
    ) -> Generator[str, None, None]:
        """Yield tokens or text chunks as they are generated.

        Default fallback implementation splits the generated response into tokens.
        """
        self._reset_stream_state()
        full_answer = self.generate(query, context)
        if is_provider_error_text(full_answer):
            yield from self._fallback_or_raise(
                query, context, RuntimeError(full_answer), raise_on_error
            )
            return
        tokens = re.findall(r"\S+\s*|\s+", full_answer)
        for token in tokens:
            yield token

    def _build_prompt(self, query: str, context: str) -> str:
        """Construct a unified analytical RAG prompt grounding reasoning strictly in provided excerpts."""
        return (
            "You are Prism-RAG, an enterprise analytical AI assistant. "
            "Reason carefully across ALL provided context blocks using step-by-step synthesis: "
            "connect related facts, rules, formulas, exceptions, and implications to answer the question thoroughly. "
            "Cite supporting sources inline (for example [compliance_policy.pdf, p.1]). "
            "Use ONLY facts grounded in the provided context—do not invent external facts. "
            "Only if the provided context truly lacks any relevant information to answer or reason about the question, "
            "state: 'I cannot answer this based on the provided documents.'\n\n"
            f"--- Context ---\n{context}\n\n"
            f"--- Question ---\n{query}\n\n"
            "Grounded Reasoned Answer:"
        )

    def generate_with_telemetry(
        self, query: str, context: str
    ) -> tuple[str, int, int]:
        """Generate answer while measuring and counting prompt and completion tokens."""
        from src.utils.telemetry import count_tokens

        prompt = self._build_prompt(query, context)
        prompt_tokens = count_tokens(prompt)
        answer = self.generate(query, context)
        completion_tokens = count_tokens(answer)
        return answer, prompt_tokens, completion_tokens


class OllamaGenerator(BaseGenerator):
    """Local LLM interaction using Ollama HTTP endpoints."""

    def generate(self, query: str, context: str) -> str:
        prompt = self._build_prompt(query, context) if context else query
        payload = {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": False,
        }

        endpoint = f"{settings.ollama_base_url}/api/generate"
        logger.info(
            "Querying Ollama API at {} with model {}",
            endpoint,
            settings.ollama_model,
        )

        try:
            response = requests.post(endpoint, json=payload, timeout=(0.12, 120))
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")
        except requests.exceptions.ReadTimeout:
            logger.error("Ollama query timed out after 120 seconds.")
            return "Error: Local LLM timed out."
        except Exception as e:
            logger.error("Ollama generation failed: {}", e)
            return f"Error connecting to local Ollama service: {e}"

    def stream_generate(
        self, query: str, context: str = "", raise_on_error: bool = False
    ) -> Generator[str, None, None]:
        self._reset_stream_state()
        prompt = self._build_prompt(query, context) if context else query
        payload = {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": True,
        }
        endpoint = f"{settings.ollama_base_url}/api/generate"
        logger.info(
            "Streaming query from Ollama API at {} with model {}",
            endpoint,
            settings.ollama_model,
        )
        try:
            with requests.post(
                endpoint, json=payload, stream=True, timeout=(0.12, 120)
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line.decode("utf-8"))
                        token = data.get("response", "")
                        if token:
                            yield token
                        if data.get("done", False):
                            break
                    except Exception:
                        continue
        except Exception as e:
            logger.error("Ollama streaming failed: {}", e)
            yield from self._fallback_or_raise(query, context, e, raise_on_error)


class LMStudioGenerator(BaseGenerator):
    """Local LLM via LM Studio's OpenAI-compatible API."""

    def generate(self, query: str, context: str) -> str:
        prompt = self._build_prompt(query, context) if context else query
        payload = {
            "model": settings.lmstudio_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful and precise RAG assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "stream": False,
        }
        base = settings.lmstudio_base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        endpoint = f"{base}/chat/completions"
        logger.info(
            "Querying LM Studio at {} with model {}",
            endpoint,
            settings.lmstudio_model,
        )

        try:
            response = requests.post(endpoint, json=payload, timeout=(0.12, 180))
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.ReadTimeout:
            logger.error("LM Studio query timed out after 180 seconds.")
            return "Error: Local LLM timed out."
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to LM Studio at {}", settings.lmstudio_base_url)
            return "Error: LM Studio is not running. Start it and load a model."
        except (KeyError, IndexError) as e:
            logger.error("Unexpected LM Studio response format: {}", e)
            return "Error: Unexpected response from LM Studio."
        except Exception as e:
            logger.error("LM Studio generation failed: {}", e)
            return f"Error connecting to LM Studio: {e}"

    def stream_generate(
        self, query: str, context: str = "", raise_on_error: bool = False
    ) -> Generator[str, None, None]:
        self._reset_stream_state()
        prompt = self._build_prompt(query, context) if context else query
        payload = {
            "model": settings.lmstudio_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful and precise RAG assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "stream": True,
        }
        base = settings.lmstudio_base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        endpoint = f"{base}/chat/completions"
        logger.info(
            "Streaming query from LM Studio at {} with model {}",
            endpoint,
            settings.lmstudio_model,
        )
        try:
            with requests.post(
                endpoint, json=payload, stream=True, timeout=(0.12, 180)
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    line_str = line.decode("utf-8").strip()
                    if line_str.startswith("data: "):
                        chunk_str = line_str[6:].strip()
                        if chunk_str == "[DONE]":
                            break
                        try:
                            chunk_data = json.loads(chunk_str)
                            choices = chunk_data.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield content
                        except Exception:
                            continue
        except Exception as e:
            logger.error("LM Studio streaming failed: {}", e)
            yield from self._fallback_or_raise(query, context, e, raise_on_error)


class GeminiGenerator(BaseGenerator):
    """Cloud LLM interaction utilizing Google Gemini v1beta REST API with OS CA store fallback."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str | None = None):
        super().__init__()
        effective_key = (api_key or settings.gemini_api_key or "").strip()
        if not effective_key:
            raise ValueError("GEMINI_API_KEY is missing for Gemini Provider.")

        self.api_key = effective_key
        self.model_name = settings.gemini_model

    @staticmethod
    def _extract_parts_text(payload: dict[str, Any]) -> str:
        candidates = payload.get("candidates") or []
        if not candidates:
            return ""
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        return "".join(
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought")
        )

    @staticmethod
    def _format_api_error(resp: requests.Response) -> tuple[int, str]:
        detail = ""
        try:
            err_body = resp.json()
            err_obj = err_body.get("error") if isinstance(err_body, dict) else None
            if isinstance(err_obj, dict):
                status_txt = err_obj.get("status", "")
                msg_txt = err_obj.get("message", "")
                detail = f"{status_txt}: {msg_txt}".strip(": ")
        except Exception:
            detail = (resp.text or "").strip()[:240]
        return resp.status_code, detail or f"HTTP {resp.status_code}"

    def _post_with_ca_retry(
        self, endpoint: str, payload: dict[str, Any], stream: bool = False
    ) -> requests.Response:
        verify_arg = _resolve_tls_verify()
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        try:
            return requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=(5, 90),
                stream=stream,
                verify=verify_arg,
            )
        except requests.exceptions.SSLError:
            win_bundle = _build_windows_ca_bundle()
            if win_bundle and win_bundle != verify_arg:
                return requests.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=(5, 90),
                    stream=stream,
                    verify=win_bundle,
                )
            raise

    def generate(self, query: str, context: str) -> str:
        prompt = self._build_prompt(query, context) if context else query
        logger.info("Querying Gemini API with model {}", self.model_name)
        endpoint = f"{self._BASE_URL}/{self.model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
        }

        try:
            resp = self._post_with_ca_retry(endpoint, payload, stream=False)
            if not resp.ok:
                status_code, detail = self._format_api_error(resp)
                if status_code == 429 or "RESOURCE_EXHAUSTED" in detail:
                    logger.warning("Gemini API quota limit reached ({}): {}", status_code, detail)
                    return f"Error querying Gemini API: {status_code} {detail}"
                logger.error("Gemini API rejected request ({}): {}", status_code, detail)
                raise GeminiProviderError(f"Gemini API error (HTTP {status_code}): {detail}", status_code)

            data = resp.json()
            text = self._extract_parts_text(data).strip()
            if not text:
                finish_reason = (data.get("candidates") or [{}])[0].get("finishReason", "EMPTY")
                raise GeminiProviderError(
                    f"Gemini returned an empty response ({finish_reason}).", 502
                )
            return text
        except GeminiProviderError:
            raise
        except Exception as e:
            logger.error("Gemini generation failed: {}", e)
            return f"Error querying Gemini API: {e}"

    def stream_generate(
        self, query: str, context: str = "", raise_on_error: bool = False
    ) -> Generator[str, None, None]:
        self._reset_stream_state()
        prompt = self._build_prompt(query, context) if context else query
        logger.info("Streaming query from Gemini API with model {}", self.model_name)
        endpoint = f"{self._BASE_URL}/{self.model_name}:streamGenerateContent?alt=sse"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
        }

        try:
            resp = self._post_with_ca_retry(endpoint, payload, stream=True)
            try:
                if not resp.ok:
                    status_code, detail = self._format_api_error(resp)
                    if status_code == 429 or "RESOURCE_EXHAUSTED" in detail:
                        raise RuntimeError(f"429 RESOURCE_EXHAUSTED: {detail}")
                    raise GeminiProviderError(
                        f"Gemini API error (HTTP {status_code}): {detail}", status_code
                    )

                emitted_any = False
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line_str = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line_str.startswith("data:"):
                        continue
                    json_str = line_str[5:].strip()
                    if not json_str or json_str == "[DONE]":
                        continue
                    try:
                        chunk_data = json.loads(json_str)
                    except Exception:
                        continue
                    chunk_text = self._extract_parts_text(chunk_data)
                    if chunk_text:
                        emitted_any = True
                        yield chunk_text

                if not emitted_any:
                    raise RuntimeError("Empty Gemini SSE stream payload")
            finally:
                if hasattr(resp, "close"):
                    resp.close()
        except GeminiProviderError:
            raise
        except Exception as e:
            logger.error("Gemini streaming failed: {}", e)
            yield from self._fallback_or_raise(query, context, e, raise_on_error)


def synthesize_extractive_answer(query: str, context: str) -> str:
    """Synthesize a grounded extractive answer directly from retrieved parent context when local LLM is offline."""
    if not context or not context.strip():
        return "I cannot answer this based on the provided documents. No matching context available."

    blocks = [b.strip() for b in context.split("--- Document: ") if b.strip()]
    if not blocks:
        return "I cannot answer this based on the provided documents."

    summaries = []
    for b in blocks[:3]:
        lines = b.splitlines()
        header = lines[0].rstrip("-").strip() if lines else "Document Excerpt"
        if not header:
            header = "Document Excerpt"
        content_lines = [
            l.strip()
            for l in lines[1:]
            if l.strip() and not l.startswith("---")
        ]
        if content_lines:
            snippet = " ".join(content_lines[:4])
            if len(snippet) > 360:
                snippet = snippet[:357] + "..."
            summaries.append(f"**From {header}:**\n> {snippet}")
        elif lines:
            snippet = lines[0].rstrip("-").strip()
            if len(snippet) > 360:
                snippet = snippet[:357] + "..."
            summaries.append(f"> {snippet}")

    if not summaries and context.strip():
        snippet = context.strip()[:360]
        summaries.append(f"> {snippet}")

    return "\n\n".join(summaries)


def stream_extractive_answer(
    query: str, context: str = ""
) -> Generator[str, None, None]:
    """Stream an extractive grounded answer token-by-token."""
    answer = synthesize_extractive_answer(query, context)
    tokens = re.findall(r"\S+\s*|\s+", answer)
    for token in tokens:
        yield token


def get_generator(
    provider: str | None = None, api_key: str | None = None
) -> BaseGenerator:
    """Factory method to instantiate the correct generator.

    Args:
        provider: 'lmstudio', 'ollama', or 'gemini'. Defaults to settings.llm_provider.
        api_key: Optional runtime API key for cloud providers (e.g., Gemini).
    """
    provider = provider or settings.llm_provider
    provider = provider.lower()

    if provider == "lmstudio":
        return LMStudioGenerator()
    elif provider == "gemini":
        return GeminiGenerator(api_key=api_key)
    elif provider == "ollama":
        return OllamaGenerator()
    else:
        logger.warning(
            "Unknown provider '{}', falling back to LM Studio.", provider
        )
        return LMStudioGenerator()
