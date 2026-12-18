"""Bounded conversation context; history is data, never an authority source."""

from .common import Denied
from .modeldata import prompt


def conversation_prompt(question, domain, messages, context):
    # The curriculum asks "[Fach] Frage": the reviewed model is asked alike.
    current = prompt(
        question if question.lstrip().startswith("[") else f"[{domain}] {question}", domain
    )
    if type(context) is not int or len(current.encode()) + 1 > context:
        raise Denied("Die aktuelle Frage überschreitet den Modellkontext.")
    # Keep complete recent turns, never cut a UTF-8 character or the current task.
    history = list(messages)
    if history and history[-1][0] == "user":
        latest = history[-1][1].strip()
        if latest.lower().startswith("modell:"):
            latest = latest.split(":", 1)[1].strip()
        if latest == question.strip():
            history.pop()
    selected = []
    used = len(current.encode()) + 1
    for role, body in reversed(history):
        if role not in ("user", "assistant") or not isinstance(body, str):
            continue
        text = ("Du: " if role == "user" else "UGIN: ") + body + "\n"
        if used + len(text.encode()) > context:
            break
        selected.append(text)
        used += len(text.encode())
    # Do not retain a response whose preceding user message fell outside the window.
    selected.reverse()
    if selected and selected[0].startswith("UGIN: "):
        selected.pop(0)
    return "".join(selected) + current
