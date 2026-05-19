#!/usr/bin/env python3
"""Simple CLI RAG chatbot over devcolorfaq.txt."""

from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import requests

FAQ_PATH = Path(__file__).resolve().parent / "devcolorfaq.txt"
TOP_K = 4
EXIT_COMMANDS = {"exit", "quit", "q"}
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def expand_query_for_retrieval(query: str) -> str:
    """Light keyword expansion to improve recall on paraphrased questions."""
    lower = query.lower()
    extra: list[str] = []
    if any(w in lower for w in ("career", "develop", "growth", "advance", "professional")):
        extra.extend(
            ["career", "development", "program", "mentorship", "A*", "squads", "goals"]
        )
    if any(w in lower for w in ("contribute", "support", "donate", "volunteer", "help")):
        extra.extend(["contribute", "financial", "mentorship", "sponsoring", "advocating"])
    if any(w in lower for w in ("cities", "city", "located", "location", "where")):
        extra.extend(
            ["cities", "events", "San Francisco", "New York", "Atlanta", "Seattle"]
        )
    if not extra:
        return query
    return f"{query} {' '.join(extra)}"


def cosine_similarity_tokens(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    dot = sum(ca[t] * cb[t] for t in ca if t in cb)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_faq_entries(path: Path) -> list[dict[str, str]]:
    """Parse FAQ file: one FAQ entry per numbered question."""
    text = path.read_text(encoding="utf-8").strip()
    chunks = re.split(r"\n(?=\d+\.\s+\*\*)", text)
    entries: list[dict[str, str]] = []

    for chunk in chunks:
        match = re.match(r"(\d+)\.\s+\*\*(.+?)\*\*\s*(.*)", chunk, re.DOTALL)
        if not match:
            continue
        num, question, answer = match.groups()
        question = question.strip()
        answer = answer.strip()
        entries.append(
            {
                "id": num,
                "question": question,
                "content": f"Question: {question}\nAnswer: {answer}",
            }
        )

    if not entries:
        raise ValueError(f"No FAQ entries parsed from {path}")
    return entries


class Retriever:
    def __init__(self, entries: list[dict[str, str]]) -> None:
        self.entries = entries
        self._content_tokens = [tokenize(e["content"]) for e in entries]
        self._question_tokens = [tokenize(e["question"]) for e in entries]

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, str]]:
        query_tokens = tokenize(expand_query_for_retrieval(query))
        scored = []
        for idx, entry in enumerate(self.entries):
            q_score = cosine_similarity_tokens(
                query_tokens, self._question_tokens[idx]
            )
            c_score = cosine_similarity_tokens(
                query_tokens, self._content_tokens[idx]
            )
            # Weight question text higher so user phrasing matches FAQ titles.
            score = 0.55 * q_score + 0.45 * c_score
            scored.append((score, idx))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:top_k]
        if not top or top[0][0] == 0.0:
            idx = 0
            return [{**self.entries[idx], "score": 0.0}]
        results = [
            {**self.entries[idx], "score": score}
            for score, idx in top
            if score > 0.0
        ]
        return self._boost_location_results(query, results)


    def _boost_location_results(
        self, query: str, results: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        location_words = ("cities", "city", "located", "location", "where")
        if not any(w in query.lower() for w in location_words):
            return results
        city_markers = (
            "san francisco",
            "new york",
            "atlanta",
            "seattle",
        )
        boosted: list[dict[str, str]] = []
        rest: list[dict[str, str]] = []
        for item in results:
            text = item["content"].lower()
            if any(marker in text for marker in city_markers):
                boosted.append({**item, "score": item["score"] + 0.5})
            else:
                rest.append(item)
        return sorted(boosted + rest, key=lambda r: r["score"], reverse=True)


def build_prompt(query: str, contexts: list[dict[str, str]]) -> str:
    blocks = []
    for c in contexts:
        answer = c["content"].split("Answer:", 1)[-1].strip()
        blocks.append(f"[FAQ #{c['id']}]\n{c['question']}\n{answer}")
    context_block = "\n\n---\n\n".join(blocks)
    return (
        "You are a helpful assistant for /dev/color. "
        "Answer the user's question using ONLY the FAQ excerpts below. "
        "Read both the Question and Answer lines in each excerpt. "
        "Be concise (2-4 sentences). "
        "If the excerpts truly do not contain the answer, say so briefly.\n\n"
        f"FAQ excerpts:\n{context_block}\n\n"
        f"User question: {query}\n\n"
        "Answer:"
    )


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")


def generate_ollama(prompt: str) -> str:
    model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def generate_answer(prompt: str) -> str:
    return generate_ollama(prompt)


def print_retrieved(contexts: list[dict[str, str]]) -> None:
    print("\n[Retrieved FAQ entries]")
    for ctx in contexts:
        print(f"  #{ctx['id']} (score={ctx['score']:.3f}): {ctx['question']}")


def chat_loop(faq_path: Path) -> None:
    entries = load_faq_entries(faq_path)
    retriever = Retriever(entries)

    print("/dev/color RAG chatbot")
    print(f"Loaded {len(entries)} FAQ entries from {faq_path.name}")
    print("Type your question, or 'exit' / 'quit' to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() in EXIT_COMMANDS:
            print("Goodbye.")
            break

        contexts = retriever.search(query)
        print_retrieved(contexts)

        prompt = build_prompt(query, contexts)
        try:
            answer = generate_answer(prompt)
        except requests.HTTPError as exc:
            print(f"\nBot: Ollama request failed ({exc}).")
            if getattr(exc.response, "status_code", None) == 404:
                model = os.environ.get("OLLAMA_MODEL", "llama3.2")
                print(f"Model '{model}' may be missing. Run: ollama pull {model}")
            continue
        except requests.RequestException as exc:
            print(
                f"\nBot: Could not reach Ollama ({exc}). "
                "Start it with: ollama serve"
            )
            continue

        print(f"\nBot: {answer}\n")


def main() -> None:
    faq_path = Path(sys.argv[1]) if len(sys.argv) > 1 else FAQ_PATH
    if not faq_path.is_file():
        print(f"FAQ file not found: {faq_path}", file=sys.stderr)
        sys.exit(1)
    chat_loop(faq_path)


if __name__ == "__main__":
    main()
