"""Tests for Mark 5.7 Hybrid QA Router."""

import sys
import pytest
from src.router import (
    Router,
    RouteType,
    arithmetic_route,
    knowledge_route,
    generation_route,
    unknown_route,
    load_knowledge_base,
    _is_unknown_question,
)


class TestArithmeticRouter:
    """Test arithmetic question detection and computation."""

    def test_detects_basic_arithmetic(self):
        """Router should identify arithmetic questions."""
        assert arithmetic_route("What is 2 + 2?") is not None
        assert arithmetic_route("What is 10 - 3?") is not None
        assert arithmetic_route("What is 6 * 7?") is not None
        assert arithmetic_route("What is 12 / 3?") is not None

    def test_computes_addition(self):
        """What is 3 + 5? -> 8"""
        assert arithmetic_route("What is 3 + 5?") == "8"
        assert arithmetic_route("What is 2 + 2?") == "4"
        assert arithmetic_route("What is 100 + 200?") == "300"

    def test_computes_subtraction(self):
        """What is 10 - 4? -> 6"""
        assert arithmetic_route("What is 10 - 4?") == "6"
        assert arithmetic_route("What is 100 - 58?") == "42"

    def test_computes_multiplication(self):
        """What is 6 * 7? -> 42"""
        assert arithmetic_route("What is 6 * 7?") == "42"
        assert arithmetic_route("What is 9 * 9?") == "81"

    def test_computes_division(self):
        """What is 12 / 3? -> 4"""
        assert arithmetic_route("What is 12 / 3?") == "4"
        assert arithmetic_route("What is 10 / 2?") == "5"

    def test_handles_aliases(self):
        """plus, minus, times, divided by should work"""
        assert arithmetic_route("What is 3 plus 5?") == "8"
        assert arithmetic_route("What is 10 minus 4?") == "6"
        assert arithmetic_route("What is 6 times 7?") == "42"
        assert arithmetic_route("What is 12 divided by 3?") == "4"
        assert arithmetic_route("What is 5 multiplied by 4?") == "20"

    def test_rejects_non_arithmetic(self):
        """What is the capital of France? -> not arithmetic"""
        assert arithmetic_route("What is the capital of France?") is None
        assert arithmetic_route("Who is the president?") is None
        assert arithmetic_route("Explain gravity") is None


class TestKnowledgeBaseRouter:
    """Test knowledge base lookup for trained facts."""

    def test_loads_knowledge_base(self):
        """Should load facts from JSON"""
        kb = load_knowledge_base()
        assert isinstance(kb, dict)
        assert len(kb) > 0
        # Check some known entries
        assert "what is the capital of france?" in kb
        assert kb["what is the capital of france?"] == "Paris"

    def test_exact_match(self):
        """What is the capital of France? -> Paris"""
        assert knowledge_route("What is the capital of France?") == "Paris"
        assert knowledge_route("What is 2 + 2?") == "4"

    def test_case_insensitive(self):
        """what is the capital of france? -> Paris"""
        assert knowledge_route("what is the capital of france?") == "Paris"
        assert knowledge_route("WHAT IS THE CAPITAL OF FRANCE?") == "Paris"
        assert knowledge_route("What Is The Capital Of France?") == "Paris"

    def test_partial_question_match(self):
        """capital of France? -> Paris (even without 'What is the')"""
        assert knowledge_route("capital of France?") == "Paris"
        assert knowledge_route("What is the capital of France") == "Paris"  # no ?

    def test_no_match_returns_none(self):
        """Unknown fact returns None to fall through to generation"""
        assert knowledge_route("What is the capital of Mars?") is None
        assert knowledge_route("Explain quantum physics") is None


class TestGenerationRouter:
    """The Generation path answers honestly instead of running the model.

    The Mark 5.6 model memorizes but does not generalize: it scores 84/84 on
    exact training pairs, only ~5/21 on paraphrases of the SAME concepts, and
    0/6 on unseen arithmetic, and emits byte soup on open-ended prompts. Those
    exact pairs are already covered by the knowledge base path, so routing a
    question to generation means "the model cannot do this reliably". Until a
    generalizing model exists, it returns 'I do not know'."""

    def test_open_questions_return_honest_fallback(self):
        """Open-ended prompts must never surface garbled fragments."""
        for q in ["Explain gravity", "How do cars work?", "Describe the ocean",
                  "Tell me about dogs", "Write a poem", "What does CPU stand for?"]:
            ans = generation_route(q)
            assert ans == "I do not know", \
                f"uncorroborated output surfaced for {q!r}: {ans!r}"

    def test_answer_is_clean(self):
        """The fallback never carries END control bytes or newlines."""
        ans = generation_route("Explain gravity")
        assert "\x1e" not in ans
        assert "\n" not in ans

    def test_accepts_generation_signature(self):
        """Callers can still pass sampling kwargs; they are accepted and ignored."""
        ans = generation_route("Explain gravity", max_new_tokens=20,
                               temperature=0.7, top_k=50, device="cpu")
        assert ans == "I do not know"

    def test_router_open_question_is_honest(self):
        """End-to-end: an open question the model cannot reliably answer
        yields an honest 'I do not know', never byte soup."""
        router = Router(device="cpu")
        for q in ["Explain gravity", "How do cars work?", "Write a poem"]:
            route_type, ans = router.route(q)
            assert route_type == RouteType.GENERATION
            assert ans == "I do not know", f"{q!r} -> {ans!r}"


class TestUnknownRouter:
    """Test unknown question handling."""

    def test_returns_i_do_not_know(self):
        """What is my mother's name? -> I do not know"""
        assert unknown_route("What is my mother's name?") == "I do not know"

    def test_detects_personal_unknown(self):
        """Personal questions route to unknown"""
        assert _is_unknown_question("What is my mother's name?")
        assert _is_unknown_question("What is my father's name?")
        assert _is_unknown_question("What is my favorite food?")
        assert _is_unknown_question("What is my favorite color?")

    def test_detects_future_unknown(self):
        """Future prediction questions route to unknown"""
        assert _is_unknown_question("When will it rain tomorrow?")
        assert _is_unknown_question("Who will win tomorrow's match?")
        assert _is_unknown_question("What will tomorrow's lottery numbers be?")


class TestRouterIntegration:
    """Test full router with all four paths."""

    def test_arithmetic_question_routes_to_arithmetic(self):
        """What is 3 + 5? -> uses arithmetic path"""
        router = Router(device="cpu")
        route_type, ans = router.route("What is 3 + 5?")
        assert route_type == RouteType.ARITHMETIC
        assert ans == "8"

    def test_fact_question_routes_to_knowledge(self):
        """What is the capital of France? -> uses knowledge path"""
        router = Router(device="cpu")
        route_type, ans = router.route("What is the capital of France?")
        assert route_type == RouteType.KNOWLEDGE
        assert ans == "Paris"

    def test_open_question_routes_to_generation(self):
        """Explain gravity -> uses generation path"""
        router = Router(device="cpu")
        route_type, ans = router.route("Explain gravity")
        assert route_type == RouteType.GENERATION
        assert isinstance(ans, str)
        assert len(ans) > 0

    def test_unknown_question_routes_to_unknown(self):
        """What is my mother's name? -> uses unknown path"""
        router = Router(device="cpu")
        route_type, ans = router.route("What is my mother's name?")
        assert route_type == RouteType.UNKNOWN
        assert ans == "I do not know"

    def test_priority_order(self):
        """Arithmetic > Knowledge > Generation > Unknown"""
        router = Router(device="cpu")

        # Arithmetic takes priority even if it could be knowledge
        route_type, _ = router.route("What is 2 + 2?")
        assert route_type == RouteType.ARITHMETIC

        # Knowledge takes priority over generation
        route_type, _ = router.route("What is the capital of France?")
        assert route_type == RouteType.KNOWLEDGE

        # Unknown takes priority over generation
        route_type, _ = router.route("What is my mother's name?")
        assert route_type == RouteType.UNKNOWN


class TestCLI:
    """Test CLI interface."""

    def test_cli_arithmetic(self):
        """python -m src.router 'What is 3 + 5?' -> 8"""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "src.router", "What is 3 + 5?"],
            capture_output=True, text=True, cwd="D:/RYUKAI"
        )
        assert result.returncode == 0
        assert "8" in result.stdout

    def test_cli_knowledge(self):
        """python -m src.router 'What is the capital of France?' -> Paris"""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "src.router", "What is the capital of France?"],
            capture_output=True, text=True, cwd="D:/RYUKAI"
        )
        assert result.returncode == 0
        assert "Paris" in result.stdout

    def test_cli_generation(self):
        """python -m src.router 'Explain gravity' -> model output"""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "src.router", "Explain gravity"],
            capture_output=True, text=True, cwd="D:/RYUKAI", timeout=30
        )
        assert result.returncode == 0
        assert len(result.stdout.strip()) > 0

    def test_cli_unknown(self):
        """python -m src.router 'What is my mother?' -> I do not know"""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "src.router", "What is my mother?"],
            capture_output=True, text=True, cwd="D:/RYUKAI"
        )
        assert result.returncode == 0
        assert "I do not know" in result.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])