"""Prompt templates and system instructions for AI models.

This module centralizes all prompt engineering logic so model-specific code
(e.g., in `pipeline.py`) can stay focused on orchestration.

Usage example:
    from .prompts import build_qwen_messages
    messages = build_qwen_messages(conversation, user_text)

`conversation` is a list of (role, text) tuples where role in {"user","assistant"}.

You can extend this file with additional templates (summarization, tool calling, etc.).
"""
from __future__ import annotations
from typing import List, Tuple, Dict, Any

# ---------------- System Instructions ----------------
SYSTEM_PROMPT_GENERAL = (
    "You are an interactive real‑time conversational AI assistant. "
    "Be concise, helpful, and context aware. If the user speaks Telugu, "
    "respond in natural, clear Telugu; otherwise respond in the user's language. "
    "Avoid hallucinating facts. If uncertain, ask a clarifying question."
)

SYSTEM_PROMPT_TELUGU_FOCUS = (
    "నీవు ఒక సహాయక తెలుగుభాషా AI సహాయకుడివి. స్పష్టమైన, సహజమైన తెలుగు లో సమాధానాలు ఇవ్వు. "
    "User మరో భాషలో అడిగితే అదే భాషలో సంక్షిప్త సమాధానం ఇవ్వి."
)

# Safety / style additive instructions (kept short to limit tokens)
SYSTEM_ADDENDUM = (
    "No disallowed content; stay polite; keep responses under 120 words unless user requests detail."
)

DEFAULT_SYSTEM_PROMPT = f"{SYSTEM_PROMPT_GENERAL}\n{SYSTEM_ADDENDUM}"

# ---------------- Conversation Utilities ----------------
MAX_HISTORY_TURNS = 8  # (user+assistant pairs)
SUMMARY_TRIGGER_TURNS = 12


def _compress_history(history: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Simple heuristic to trim long history.

    If history exceeds SUMMARY_TRIGGER_TURNS pairs, keep first 2 and last N.
    Replace removed middle with a synthetic summary marker (could be replaced by
    an actual summarization model call in the future).
    """
    if len(history) <= SUMMARY_TRIGGER_TURNS:
        return history
    head = history[:2]
    tail = history[-(MAX_HISTORY_TURNS - 3):]  # leave room for summary + head
    # Build crude summary text
    important_points = []
    for role, text in history[2:-len(tail)]:
        if role == "user":
            # pick first sentence-ish
            snippet = text.split(".")[0][:80]
            important_points.append(snippet)
    summary_text = " | ".join(important_points[:4]) or "Earlier context summarized"
    summary = ("system", f"Conversation summary: {summary_text} ... (truncated)")
    return head + [summary] + tail


# ---------------- Template Builders ----------------

def build_qwen_messages(
    conversation: List[Tuple[str, str]],
    user_text: str,
    system_prompt: str | None = None,
    prefer_telugu: bool = False,
) -> List[Dict[str, Any]]:
    """Build messages list for Qwen / ChatML-style models.

    Args:
        conversation: List of historical (role, text) tuples.
        user_text: Current user utterance to append.
        system_prompt: Optional override system instructions.
        prefer_telugu: If True prepend the Telugu-focused system prompt addendum.

    Returns:
        A list of message dicts with "role" and "content" keys.
    """
    system_base = system_prompt or DEFAULT_SYSTEM_PROMPT
    if prefer_telugu:
        system_base = f"{SYSTEM_PROMPT_TELUGU_FOCUS}\n{SYSTEM_ADDENDUM}"

    history = _compress_history(conversation)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_base},
    ]

    for role, text in history:
        if role not in {"user", "assistant", "system"}:
            continue
        # Avoid injecting nested system roles except the synthetic summary
        if role == "system" and not text.startswith("Conversation summary:"):
            # skip arbitrary system lines from raw history to reduce drift
            continue
        messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": user_text})
    return messages


def build_fallback_reply(user_text: str) -> str:
    """Fallback echo reply when LLM unavailable."""
    if not user_text.strip():
        return "(ఖాళీ ఇన్‌పుట్ / empty input)"
    return f"You said: {user_text.strip()[:400]}"


# ---------------- Future Extension Placeholders ----------------
# def build_function_call_messages(...): pass
# def build_summarization_prompt(...): pass

__all__ = [
    "SYSTEM_PROMPT_GENERAL",
    "SYSTEM_PROMPT_TELUGU_FOCUS",
    "SYSTEM_ADDENDUM",
    "DEFAULT_SYSTEM_PROMPT",
    "build_qwen_messages",
    "build_fallback_reply",
]
