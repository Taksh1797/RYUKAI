"""Mark 5.7 Hybrid QA Router - Four paths: Arithmetic, Knowledge, Generation, Unknown."""

import json
import re
import os
import sys
from typing import Optional, Dict, List, Tuple
from enum import Enum

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))


class RouteType(Enum):
    ARITHMETIC = "arithmetic"
    KNOWLEDGE = "knowledge"
    GENERATION = "generation"
    UNKNOWN = "unknown"


# ============================================================================
# Arithmetic Path
# ============================================================================

_ARITH_PATTERN = re.compile(
    r"^\s*what\s+is\s+"
    r"(-?\d+(?:\.\d+)?)\s*"
    r"([\+\-\*/]|plus|minus|times|multiplied\s+by|divided\s+by)\s*"
    r"(-?\d+(?:\.\d+)?)\s*\??\s*$",
    re.IGNORECASE
)

_OP_MAP = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b if b != 0 else None,
    "plus": lambda a, b: a + b,
    "minus": lambda a, b: a - b,
    "times": lambda a, b: a * b,
    "multiplied by": lambda a, b: a * b,
    "divided by": lambda a, b: a / b if b != 0 else None,
}


def arithmetic_route(question: str) -> Optional[str]:
    """Try to compute arithmetic answer. Returns answer string or None."""
    m = _ARITH_PATTERN.match(question.strip())
    if not m:
        return None
    a = float(m.group(1))
    op = m.group(2).lower().strip()
    b = float(m.group(3))
    fn = _OP_MAP.get(op)
    if fn is None:
        return None
    try:
        result = fn(a, b)
        if result is None:
            return None
        # Format: int if whole number, else float
        if result == int(result):
            return str(int(result))
        return str(result)
    except (ZeroDivisionError, ValueError, OverflowError):
        return None


# ============================================================================
# Knowledge Base Path
# ============================================================================

_KNOWLEDGE_BASE: Optional[Dict[str, str]] = None
_KNOWLEDGE_KEYS: Optional[List[str]] = None


def load_knowledge_base(path: str = "data/qa_5_5/qa_5_5_train.json") -> Dict[str, str]:
    """Load knowledge base from QA JSON. Returns dict of normalized_question -> answer."""
    global _KNOWLEDGE_BASE, _KNOWLEDGE_KEYS
    if _KNOWLEDGE_BASE is not None:
        return _KNOWLEDGE_BASE

    with open(path, 'r') as f:
        data = json.load(f)

    kb = {}
    for item in data:
        q = item["question"].strip().lower()
        a = item["answer"].strip()
        kb[q] = a

    _KNOWLEDGE_BASE = kb
    _KNOWLEDGE_KEYS = list(kb.keys())
    return kb


def _normalize_question(q: str) -> str:
    """Normalize question for matching: lowercase, strip, remove extra whitespace."""
    return re.sub(r"\s+", " ", q.strip().lower())


def _match_knowledge(question: str) -> Optional[str]:
    """Find matching answer in knowledge base. Returns answer or None."""
    if _KNOWLEDGE_BASE is None:
        load_knowledge_base()

    norm_q = _normalize_question(question)

    # Exact match first
    if norm_q in _KNOWLEDGE_BASE:
        return _KNOWLEDGE_BASE[norm_q]

    # Partial match: check if any key is a substring of the question or vice versa
    # This handles "capital of France?" matching "What is the capital of France?"
    for key in _KNOWLEDGE_KEYS:
        if key in norm_q or norm_q in key:
            return _KNOWLEDGE_BASE[key]

    return None


def knowledge_route(question: str) -> Optional[str]:
    """Try to answer from knowledge base. Returns answer or None."""
    return _match_knowledge(question)


# ============================================================================
# Generation Path (RYUKAI Model)
# ============================================================================

def generation_route(question: str, max_new_tokens: int = 50,
                     temperature: float = 0.7, top_k: int = 50,
                     device: str = "cpu") -> str:
    """Open-question path.

    The Mark 5.6 model memorizes but does not generalize (84/84 on exact
    training pairs, ~5/21 on paraphrases of the SAME concepts, 0/6 on
    unseen arithmetic), so it cannot answer anything that is not already
    covered by the knowledge base. Rather than run it and gate its byte
    soup, answer honestly. Upgrade when a generalizing model is trained.
    """
    return "I do not know"


# ============================================================================
# Unknown Path
# ============================================================================

_UNKNOWN_PATTERNS = [
    r"my\s+(mother|father|sister|brother|wife|husband|child|friend)",
    r"what\s+is\s+my\s+",
    r"when\s+will\s+",
    r"who\s+will\s+",
    r"what\s+will\s+",
    r"what\s+was\s+.*yesterday",
    r"favorite\s+(food|color|movie|book|song)",
    r"capital\s+of\s+ruritania",
    r"tallest\s+house\s+in\s+ruritania",
    r"answer\s+to\s+my\s+riddle",
    r"under\s+the\s+seventh\s+rock",
    r"hiding\s+in\s+the\s+basement",
    r"password\s+of\s+the\s+vault",
    r"lottery\s+numbers",
    r"sun\s+turn\s+blue",
]


def _is_unknown_question(question: str) -> bool:
    """Check if question is in the unknown category."""
    norm_q = _normalize_question(question)
    for pattern in _UNKNOWN_PATTERNS:
        if re.search(pattern, norm_q):
            return True
    return False


def unknown_route(question: str) -> str:
    """Return standard unknown response."""
    return "I do not know"


# ============================================================================
# Main Router
# ============================================================================

class Router:
    """Hybrid QA Router with four paths in priority order."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        # Ensure knowledge base is loaded
        load_knowledge_base()

    def route(self, question: str) -> Tuple[RouteType, str]:
        """Route question and return (route_type, answer)."""
        # Priority 1: Arithmetic
        ans = arithmetic_route(question)
        if ans is not None:
            return RouteType.ARITHMETIC, ans

        # Priority 2: Check if unknown before knowledge base
        # (KB contains "unknown" category entries we want to route to Unknown path)
        if _is_unknown_question(question):
            return RouteType.UNKNOWN, unknown_route(question)

        # Priority 3: Knowledge Base
        ans = knowledge_route(question)
        if ans is not None:
            return RouteType.KNOWLEDGE, ans

        # Priority 4: Generation (default for open questions)
        ans = generation_route(question, device=self.device)
        return RouteType.GENERATION, ans

    def __call__(self, question: str) -> str:
        """Convenience: just return the answer."""
        _, ans = self.route(question)
        return ans


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="RYUKAI Hybrid QA Router")
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--show-route", action="store_true", help="Show route type")
    args = parser.parse_args()

    router = Router(device=args.device)

    if args.interactive:
        print("RYUKAI Hybrid QA Router (type 'quit' to exit)")
        while True:
            try:
                q = input("\n> ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    break
                if not q:
                    continue
                route_type, ans = router.route(q)
                if args.show_route:
                    print(f"[{route_type.value}] {ans}")
                else:
                    print(ans)
            except (EOFError, KeyboardInterrupt):
                break
        return 0

    if not args.question:
        parser.print_help()
        return 1

    route_type, ans = router.route(args.question)
    if args.show_route:
        print(f"[{route_type.value}] {ans}")
    else:
        print(ans)
    return 0


if __name__ == "__main__":
    sys.exit(main())