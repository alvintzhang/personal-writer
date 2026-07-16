#!/usr/bin/env python3
"""voice-writer — a style-prompted writing assistant trained on your own writing.

This does NOT fine-tune a model. Instead it reads a corpus of your writing,
distills it into a reusable "style card," and prompts a model to write in your
voice. It's the fastest, cheapest way to get a "model of your writing," and the
corpus you build here is exactly what you'd need to graduate to real
fine-tuning later.

Two backends, chosen with the VOICE_WRITER_BACKEND environment variable:
    ollama  (default)  Runs a local model like Qwen via Ollama. Free, private,
                       offline. Needs Ollama installed and a model pulled.
    claude             Uses the Anthropic API (Claude). Higher quality, costs a
                       few cents per run, needs ANTHROPIC_API_KEY.

Commands:
    analyze                 Build (or rebuild) the style card from your corpus.
    draft "<instruction>"   Write something new in your voice.
    rewrite <file|->        Rewrite existing text (or stdin) in your voice.

Put your writing (.txt / .md) in the corpus/ directory, then run `analyze`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
STYLE_CARD_PATH = ROOT / ".voice_style_card.md"

# --- Backend configuration (env-driven) ------------------------------------
BACKEND = os.environ.get("VOICE_WRITER_BACKEND", "ollama").lower()
_DEFAULT_MODEL = {"ollama": "qwen3", "claude": "claude-opus-4-8"}
MODEL = os.environ.get("VOICE_WRITER_MODEL", _DEFAULT_MODEL.get(BACKEND, "qwen3"))
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
# Local models have a fixed context window; keep the corpus samples bounded.
OLLAMA_NUM_CTX = int(os.environ.get("VOICE_WRITER_NUM_CTX", "16384"))

# How much of the raw corpus to include as reference samples alongside the
# distilled style card. Keeps requests bounded while preserving voice.
MAX_SAMPLE_CHARS = 40_000
MAX_OUTPUT_TOKENS = 8_000


# --- Corpus handling -------------------------------------------------------
def load_corpus() -> list[tuple[str, str]]:
    """Return a list of (filename, text) for every writing sample in corpus/."""
    if not CORPUS_DIR.exists():
        sys.exit(
            f"No corpus directory found at {CORPUS_DIR}.\n"
            "Create it and add some of your writing as .txt or .md files."
        )
    samples: list[tuple[str, str]] = []
    for path in sorted(CORPUS_DIR.rglob("*")):
        if path.suffix.lower() not in (".txt", ".md"):
            continue
        if path.name.upper().startswith("README"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            samples.append((path.name, text))
    if not samples:
        sys.exit(
            f"No writing samples found in {CORPUS_DIR}.\n"
            "Add some .txt or .md files containing your own writing, then rerun."
        )
    return samples


def corpus_blob(samples: list[tuple[str, str]], limit: int | None = None) -> str:
    """Concatenate samples into a single labeled blob, optionally truncated."""
    parts = [f"=== SAMPLE: {name} ===\n{text}" for name, text in samples]
    blob = "\n\n".join(parts)
    if limit is not None and len(blob) > limit:
        blob = blob[:limit] + "\n\n[...additional samples truncated...]"
    return blob


# --- Prompt construction ---------------------------------------------------
def analyze_prompt(samples: list[tuple[str, str]]) -> str:
    return (
        "Below is a corpus of writing, all by the same author. Study it closely "
        "and produce a detailed STYLE CARD that captures how this person writes "
        "— specific enough that another writer could convincingly imitate them.\n\n"
        "Cover, with concrete examples drawn from the text:\n"
        "- Voice & tone (formal/casual, warm/dry, earnest/ironic, etc.)\n"
        "- Sentence rhythm and length; paragraph structure\n"
        "- Punctuation habits (em dashes, semicolons, parentheticals, lists)\n"
        "- Vocabulary and recurring phrases; level of jargon\n"
        "- How they open and close pieces\n"
        "- Rhetorical moves (analogies, hedging, directness, humor)\n"
        "- What they avoid\n\n"
        "Write the style card as reusable instructions addressed to a writer who "
        "must produce new text in this voice. Do not summarize the content of the "
        "samples — describe the STYLE.\n\n"
        f"CORPUS:\n\n{corpus_blob(samples)}"
    )


def voice_system_text(style_card: str, samples: list[tuple[str, str]]) -> str:
    """Frozen system prompt: persona + style card + reference samples."""
    return (
        "You are a writing assistant that produces text in one specific person's "
        "voice. You have two resources: a STYLE CARD describing how they write, "
        "and REFERENCE SAMPLES of their actual writing. Match their voice as "
        "closely as you can — rhythm, diction, punctuation, structure, and tone. "
        "Write only the requested text, with no preamble, no meta-commentary, and "
        "no quotation marks around the whole thing.\n\n"
        f"=== STYLE CARD ===\n{style_card}\n\n"
        f"=== REFERENCE SAMPLES ===\n{corpus_blob(samples, MAX_SAMPLE_CHARS)}"
    )


# --- Backends --------------------------------------------------------------
def chat(system_text: str | None, user_text: str) -> str:
    """Dispatch a single-turn chat to the configured backend."""
    if BACKEND == "ollama":
        return _chat_ollama(system_text, user_text)
    if BACKEND == "claude":
        return _chat_claude(system_text, user_text)
    sys.exit(
        f"Unknown VOICE_WRITER_BACKEND={BACKEND!r}. Use 'ollama' or 'claude'."
    )


def _chat_ollama(system_text: str | None, user_text: str) -> str:
    messages: list[dict] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"num_ctx": OLLAMA_NUM_CTX},
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")
        if e.code == 404:
            sys.exit(
                f"Model '{MODEL}' isn't available in Ollama. Pull it first:\n"
                f"    ollama pull {MODEL}"
            )
        sys.exit(f"Ollama error {e.code}: {detail}")
    except urllib.error.URLError as e:
        sys.exit(
            f"Couldn't reach Ollama at {OLLAMA_HOST} ({e.reason}).\n"
            "Is Ollama running? Start it with `ollama serve` (or the desktop app)."
        )
    content = data.get("message", {}).get("content", "")
    # Qwen (and other reasoning models) may wrap chain-of-thought in <think>…</think>.
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    return content.strip()


def _chat_claude(system_text: str | None, user_text: str) -> str:
    try:
        import anthropic
    except ImportError:
        sys.exit(
            "The 'anthropic' package isn't installed. Either:\n"
            "    pip install anthropic\n"
            "or use the free local backend: VOICE_WRITER_BACKEND=ollama"
        )
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    system = None
    if system_text:
        # Cache the frozen prefix — it's identical across draft/rewrite calls.
        system = [
            {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}
        ]
    kwargs = dict(
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": user_text}],
    )
    if system:
        kwargs["system"] = system
    with client.messages.stream(**kwargs) as stream:
        message = stream.get_final_message()
    return next((b.text for b in message.content if b.type == "text"), "").strip()


# --- Commands --------------------------------------------------------------
def cmd_analyze(_args: argparse.Namespace) -> None:
    samples = load_corpus()
    total_chars = sum(len(t) for _, t in samples)
    print(
        f"Analyzing {len(samples)} sample(s), {total_chars:,} characters of your "
        f"writing via {BACKEND}:{MODEL}...",
        file=sys.stderr,
    )
    card = chat(None, analyze_prompt(samples))
    if not card:
        sys.exit("The model returned no style card. Try again or check the backend.")
    STYLE_CARD_PATH.write_text(card + "\n", encoding="utf-8")
    print(f"\nStyle card written to {STYLE_CARD_PATH}", file=sys.stderr)
    print("You can edit it by hand to fine-tune the voice.\n", file=sys.stderr)
    print(card)


def ensure_style_card() -> str:
    if not STYLE_CARD_PATH.exists():
        print("No style card yet — building one first...", file=sys.stderr)
        cmd_analyze(argparse.Namespace())
    return STYLE_CARD_PATH.read_text(encoding="utf-8")


def generate(user_content: str) -> str:
    samples = load_corpus()
    card = ensure_style_card()
    return chat(voice_system_text(card, samples), user_content)


def cmd_draft(args: argparse.Namespace) -> None:
    instruction = " ".join(args.instruction).strip()
    if not instruction:
        sys.exit('Give me something to write, e.g. draft "a thank-you email to a mentor"')
    print(generate(f"Write the following, in my voice:\n\n{instruction}"))


def cmd_rewrite(args: argparse.Namespace) -> None:
    if args.source == "-":
        source_text = sys.stdin.read()
    else:
        path = Path(args.source)
        if not path.exists():
            sys.exit(f"File not found: {path}")
        source_text = path.read_text(encoding="utf-8", errors="ignore")
    source_text = source_text.strip()
    if not source_text:
        sys.exit("Nothing to rewrite.")
    print(
        generate(
            "Rewrite the following text so it reads as if I wrote it, in my "
            "voice — keep the meaning, change the style:\n\n" + source_text
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voice-writer",
        description="A style-prompted writing assistant trained on your own writing.",
        epilog=(
            "Backend is set with VOICE_WRITER_BACKEND=ollama (default, free/local) "
            "or =claude (Anthropic API). Model with VOICE_WRITER_MODEL."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Build/rebuild the style card from your corpus.")
    p_analyze.set_defaults(func=cmd_analyze)

    p_draft = sub.add_parser("draft", help="Write something new in your voice.")
    p_draft.add_argument("instruction", nargs="+", help="What to write.")
    p_draft.set_defaults(func=cmd_draft)

    p_rewrite = sub.add_parser("rewrite", help="Rewrite a file (or stdin with -) in your voice.")
    p_rewrite.add_argument("source", help="Path to a text file, or - for stdin.")
    p_rewrite.set_defaults(func=cmd_rewrite)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
