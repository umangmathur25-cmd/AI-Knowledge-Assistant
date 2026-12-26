"""Calls the Gemini API. The key is read from an environment variable."""

import http.client
import json
import os
import urllib.error
import urllib.request

API_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
           "{model}:generateContent")


class LLMError(Exception):
    """An API problem with a message that is safe to show the user."""


def ask_gemini(prompt, model, temperature, max_tokens):
    """Return (answer_text, total_tokens_or_None)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set.")

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature,
                             "maxOutputTokens": max_tokens},
    }
    request = urllib.request.Request(
        API_URL.format(model=model),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "x-goog-api-key": api_key},
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = json.load(reply)
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise LLMError("The model returned an empty answer.")
        return text, data.get("usageMetadata", {}).get("totalTokenCount")
    except urllib.error.HTTPError as error:
        messages = {
            400: "Request rejected. Check your API key and settings.",
            401: "Authentication failed. Check your API key.",
            403: "Access denied. Check your API key.",
            404: "Model not found. Check the model name.",
            429: "Rate limit reached. Wait a minute and try again.",
            503: "The model is busy. Please try again.",
        }
        raise LLMError(messages.get(
            error.code, f"API error (HTTP {error.code}).")) from None
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException,
            ConnectionError):
        raise LLMError("Network problem or timeout. Try again.") from None
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise LLMError("Unexpected response from the API.") from None
