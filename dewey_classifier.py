#!/usr/bin/env python3
"""
AI-ish Dewey Decimal classifier.

Highlights:
- Walks a directory tree and reads any reasonably decodable file (UTF-8/latin-1 fallback).
- Uses lightweight “AI” heuristics: keyword weighting, file-type hints, and patchy
  contextual scoring to map each file into a top-level Dewey Decimal bucket.
- Optionally moves files into Dewey folders or just catalogs them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    import requests  # type: ignore
except ImportError:
    requests = None  # type: ignore


@dataclass(frozen=True)
class DeweyCategory:
    code: str
    label: str
    keywords: Tuple[str, ...]
    weight: float = 1.0


DEWEY_CATEGORIES: Tuple[DeweyCategory, ...] = (
    DeweyCategory("000", "Computer science, information, general works", ("computer", "code", "software", "data", "logic", "program", "ai")),
    DeweyCategory("100", "Philosophy & psychology", ("philosophy", "ethics", "mind", "behavior", "psyche", "cognitive")),
    DeweyCategory("200", "Religion", ("religion", "spiritual", "faith", "theology", "ritual")),
    DeweyCategory("300", "Social sciences", ("society", "economics", "politics", "law", "education", "sociology")),
    DeweyCategory("400", "Language", ("language", "linguistics", "grammar", "translation")),
    DeweyCategory("500", "Science", ("biology", "physics", "chemistry", "math", "astronomy", "experiment")),
    DeweyCategory("600", "Technology", ("engineering", "medicine", "robotics", "technology", "design")),
    DeweyCategory("700", "Arts & recreation", ("art", "music", "painting", "film", "recreation", "design")),
    DeweyCategory("800", "Literature", ("novel", "poetry", "story", "literature", "drama")),
    DeweyCategory("900", "History & geography", ("history", "geography", "travel", "culture", "anthropology")),
)

TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
    ".css", ".html", ".xml", ".csv", ".tsv", ".java", ".c", ".cpp", ".rs",
    ".go", ".kt", ".swift", ".rb", ".php", ".sql",
}

SAFE_BINARY_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".mp3", ".mp4"}


def read_any_text(path: Path, char_limit: int = 12000) -> str:
    """
    Read file contents and return lowercase text if it looks readable.
    Attempts UTF-8, then latin-1. Returns empty string for binary-ish files.
    """
    try:
        data = path.read_bytes()[: char_limit * 4]
    except OSError:
        return ""

    for encoding in ("utf-8", "latin-1"):
        try:
            text = data.decode(encoding, errors="ignore")
            if looks_like_text(text):
                return text[:char_limit].lower()
        except UnicodeDecodeError:
            continue
    return ""


def looks_like_text(sample: str, threshold: float = 0.80) -> bool:
    if not sample:
        return False
    printable = sum(ch in string.printable for ch in sample)
    return printable / len(sample) >= threshold


def tokenize(text: str) -> Counter:
    translator = str.maketrans({ch: " " for ch in string.punctuation})
    cleaned = text.translate(translator)
    tokens = cleaned.split()
    return Counter(tokens)


def semantic_score(tokens: Counter, keywords: Iterable[str], weight: float) -> float:
    score = 0.0
    for kw in keywords:
        score += tokens.get(kw, 0)
    return score * weight


def extension_hint(path: Path) -> Dict[str, float]:
    ext = path.suffix.lower()
    hints: Dict[str, float] = defaultdict(float)
    if ext in TEXT_EXTENSIONS:
        hints["000"] += 1.0
    if ext in {".py", ".js", ".ts", ".java", ".rs", ".go", ".cpp", ".c"}:
        hints["000"] += 2.0
    if ext in {".md", ".txt"}:
        hints["800"] += 0.5
    if ext in {".csv", ".tsv"}:
        hints["500"] += 1.0
        hints["300"] += 0.5
    return hints


class SimpleAIClassifier:
    """
    Pseudo-AI classifier: combines token scoring, extension hints, and
    tf-idf-ish normalization to pick a Dewey bucket.
    """

    def __init__(self, categories: Iterable[DeweyCategory]):
        self.categories = tuple(categories)

    def classify(self, path: Path) -> DeweyCategory:
        snippet = read_any_text(path)
        tokens = tokenize(snippet) if snippet else Counter()

        scores: Dict[str, float] = defaultdict(float)
        for category in self.categories:
            scores[category.code] += semantic_score(tokens, category.keywords, category.weight)

        # extension hints
        for code, hint in extension_hint(path).items():
            scores[code] += hint

        if not snippet and path.suffix.lower() in SAFE_BINARY_EXTENSIONS:
            scores["700"] += 0.5  # images considered art-ish by default

        # fallback: prefer 000 if no info
        if not scores:
            return self.categories[0]

        # choose best score (ties resolved by lowest code)
        best_code = max(scores.items(), key=lambda item: (item[1], -int(item[0])))[0]
        for category in self.categories:
            if category.code == best_code:
                return category
        return self.categories[0]


class DeweyOrganizer:
    def __init__(
        self,
        root: Path,
        output: Path,
        move_files: bool = False,
        use_chatgpt: bool = False,
        openai_model: str = "gpt-4o-mini",
    ) -> None:
        self.root = root
        self.output = output
        self.move_files = move_files
        self.stats = defaultdict(int)
        self.classifier = SimpleAIClassifier(DEWEY_CATEGORIES)
        if use_chatgpt and requests is None:
            print("ChatGPT mode requested but the 'requests' package is unavailable. Falling back to local heuristics.")
            use_chatgpt = False
        self.use_chatgpt = use_chatgpt
        self.openai_model = openai_model
        self.openai_api_key = os.getenv("OPENAI_API_KEY")

    def classify(self) -> None:
        files = [p for p in self.root.rglob("*") if p.is_file()]
        for file_path in files:
            if self.output in file_path.parents:
                continue
            category = self._classify_file(file_path)
            self.stats[category.code] += 1
            self._handle_file(file_path, category)

    def _classify_file(self, file_path: Path) -> DeweyCategory:
        if self.use_chatgpt and self.openai_api_key and requests is not None:
            snippet = read_any_text(file_path)
            category = self._chatgpt_classify(file_path, snippet)
            if category:
                return category
        return self.classifier.classify(file_path)

    def _chatgpt_classify(self, file_path: Path, snippet: str | None) -> DeweyCategory | None:
        prompt = build_prompt(file_path, snippet or "")
        payload = {
            "model": self.openai_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert librarian assigning top-level Dewey Decimal classes. "
                        "Respond using JSON with keys 'code' and 'reason'."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except Exception:
            return None

        code = parse_code_from_response(content)
        if not code:
            return None
        for category in DEWEY_CATEGORIES:
            if category.code == code:
                return category
        return None


    def _handle_file(self, path: Path, category: DeweyCategory) -> None:
        folder_name = f"{category.code}_{category.label.replace(' ', '_')}"
        target_dir = self.output / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        if self.move_files:
            shutil.move(str(path), target_dir / path.name)
        else:
            csv_path = target_dir / "catalog.csv"
            write_header = not csv_path.exists()
            with csv_path.open("a", encoding="utf-8", newline="") as csvfile:
                writer = csv.writer(csvfile)
                if write_header:
                    writer.writerow(["relative_path", "size_bytes", "category", "suffix"])
                writer.writerow([
                    str(path.relative_to(self.root)),
                    path.stat().st_size,
                    f"{category.code} {category.label}",
                    path.suffix or "(none)",
                ])

    def report(self) -> str:
        lines = ["Classification summary:"]
        for category in DEWEY_CATEGORIES:
            lines.append(f"  {category.code}: {self.stats.get(category.code, 0)} file(s)")
        lines.append("\nMode: " + ("MOVE" if self.move_files else "CATALOG ONLY"))
        lines.append(f"Output folder: {self.output}")
        return "\n".join(lines)


def build_prompt(file_path: Path, snippet: str) -> str:
    category_list = "\n".join(f"{c.code}: {c.label}" for c in DEWEY_CATEGORIES)
    preview = snippet[:2000] if snippet else "(no readable text extracted)"
    return (
        f"File name: {file_path.name}\n"
        f"Extension: {file_path.suffix or '(none)'}\n"
        f"Size: {file_path.stat().st_size} bytes\n"
        "Available Dewey top-level classes:\n"
        f"{category_list}\n\n"
        "Choose the single best code. Do not invent new codes.\n"
        f"Content preview:\n{preview}"
    )


def parse_code_from_response(content: str) -> str:
    try:
        data = json.loads(content)
        code = str(data.get("code", "")).strip()
        if code:
            return code
    except Exception:
        pass
    for category in DEWEY_CATEGORIES:
        if category.code in content:
            return category.code
    return ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Dewey classifier for any readable file.")
    parser.add_argument("root", nargs="?", default=".", help="Root folder to scan (default: current directory)")
    parser.add_argument("--out", default="dewey_catalog", help="Destination directory for Dewey folders.")
    parser.add_argument("--move", action="store_true", help="Physically move files into their Dewey folders.")
    parser.add_argument("--use-chatgpt", action="store_true", help="Route classification through ChatGPT when possible.")
    parser.add_argument("--openai-model", default="gpt-4o-mini", help="ChatGPT model name (default: gpt-4o-mini).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output = (root / args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)

    organizer = DeweyOrganizer(
        root=root,
        output=output,
        move_files=args.move,
        use_chatgpt=args.use_chatgpt,
        openai_model=args.openai_model,
    )
    organizer.classify()
    print(organizer.report())


if __name__ == "__main__":
    main()

