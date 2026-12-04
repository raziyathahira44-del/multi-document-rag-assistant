"""Two-stage refusal and citation formatting, with retrieval and the LLM replaced by fakes."""
import pytest
from langchain_core.documents import Document

import config
import rag


class FakeLLM:
    """Records the prompt it receives and returns a fixed reply."""

    instances = []

    def __init__(self, reply):
        self.reply = reply
        self.messages = None
        FakeLLM.instances.append(self)

    def invoke(self, messages):
        self.messages = messages
        return type("Reply", (), {"content": self.reply})()


@pytest.fixture
def setup(monkeypatch):
    """Configure fake retrieval hits and a fake LLM reply for one test."""
    FakeLLM.instances.clear()
    state = {"hits": [], "reply": "An answer [1]."}
    monkeypatch.setattr(rag, "retrieve", lambda question: state["hits"])
    monkeypatch.setattr(rag, "ChatOllama", lambda **kwargs: FakeLLM(state["reply"]))
    monkeypatch.setattr(config, "MIN_RELEVANCE", 0.35)
    return state


def hit(text, source="report.pdf", page=1, score=0.8, method="text"):
    return Document(text, {"source": source, "page": page, "method": method}), score


def test_answers_with_sources(setup):
    setup["hits"] = [hit("Revenue grew 12%.", page=4, score=0.81234), hit("Costs fell.", page=7, score=0.6)]
    setup["reply"] = "Revenue grew 12% [1]."

    result = rag.answer("How much did revenue grow?")

    assert result["found"] is True
    assert result["answer"] == "Revenue grew 12% [1]."
    assert [s["id"] for s in result["sources"]] == [1, 2]
    assert result["sources"][0] == {"id": 1, "file": "report.pdf", "page": 4, "method": "text",
                                    "relevance": 0.812, "text": "Revenue grew 12%."}


def test_prompt_contains_numbered_passages_with_file_and_page(setup):
    setup["hits"] = [hit("Alpha text", source="a.pdf", page=2), hit("Beta text", source="b.pdf", page=9)]

    rag.answer("question?")

    human_prompt = FakeLLM.instances[0].messages[-1][1]
    assert "[1] (a.pdf, page 2)\nAlpha text" in human_prompt
    assert "[2] (b.pdf, page 9)\nBeta text" in human_prompt
    assert human_prompt.endswith("Question: question?")


def test_guard_1_no_hits_skips_llm(setup):
    setup["hits"] = []

    result = rag.answer("Anything?")

    assert result == {"answer": rag.NOT_FOUND, "found": False, "sources": []}
    assert FakeLLM.instances == []


def test_guard_1_low_relevance_skips_llm(setup):
    setup["hits"] = [hit("Unrelated text", score=0.2)]

    result = rag.answer("Off-topic question")

    assert result["found"] is False
    assert result["answer"] == rag.NOT_FOUND
    assert len(result["sources"]) == 1          # sources are still shown for transparency
    assert FakeLLM.instances == []


def test_relevance_exactly_at_threshold_is_accepted(setup):
    setup["hits"] = [hit("Borderline text", score=0.35)]

    assert rag.answer("Borderline?")["found"] is True


@pytest.mark.parametrize("reply", ["NOT_FOUND", "not_found", "NOT_FOUND - the passages don't say.",
                                   "[1] NOT_FOUND", "[1][2] NOT_FOUND", " [3]  not_found."])
def test_guard_2_model_says_not_found(setup, reply):
    setup["hits"] = [hit("Some text", score=0.9)]
    setup["reply"] = reply

    result = rag.answer("Question the passages can't answer")

    assert result["found"] is False
    assert result["answer"] == rag.NOT_FOUND


def test_answer_that_merely_mentions_citations_is_kept(setup):
    setup["hits"] = [hit("CGPA of 9.0 or above earns a 50% waiver.", score=0.9)]
    setup["reply"] = "[1] A CGPA of 9.0 or above is required."

    result = rag.answer("What CGPA is needed?")

    assert result["found"] is True
    assert result["answer"].startswith("[1] A CGPA")
