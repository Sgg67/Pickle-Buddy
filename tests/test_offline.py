"""Tests that run without API keys. Every outside service is replaced."""
import os
from unittest.mock import patch

import pytest
from langchain.messages import AIMessage
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

os.environ.setdefault("GEMINI_API_KEY", "test")
os.environ.setdefault("PINECONE_API_KEY", "test")

with patch("langchain_pinecone.PineconeVectorStore") as store:
    from backend import agent as core


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class BusyModel(FakeModel):
    def _generate(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE")


def answers(text):
    call = {"name": "retrieve_context", "args": {"query": text}, "id": "1"}
    return [AIMessage(content="", tool_calls=[call]), AIMessage(content=text)]


@pytest.fixture(autouse=True)
def documents(monkeypatch):
    docs = [Document(page_content="7 feet", metadata={"source": "USAP-Official-Rulebook"})]
    core.vectorstore.as_retriever.return_value.invoke.return_value = docs


def test_backup_model_answers_when_the_first_is_busy(monkeypatch):
    monkeypatch.setattr(core, "model", BusyModel(messages=iter([])))
    monkeypatch.setattr(core, "fallback_models", [FakeModel(messages=iter(answers("Seven feet.")))])
    result = core.run_llm("How deep is the kitchen?", thread_id="busy")
    assert result["answer"] == "Seven feet."
    assert [d.metadata["source"] for d in result["context"]] == ["USAP-Official-Rulebook"]


def test_sources_belong_to_the_latest_answer(monkeypatch):
    monkeypatch.setattr(core, "fallback_models", [BusyModel(messages=iter([]))])
    monkeypatch.setattr(core, "model", FakeModel(messages=iter([*answers("One."), AIMessage(content="Two.")])))
    assert len(core.run_llm("first", thread_id="t")["context"]) == 1
    assert core.run_llm("second", thread_id="t")["context"] == []


@pytest.mark.parametrize("message,expected", [
    ("503 UNAVAILABLE", "busy"),
    ("429 RESOURCE_EXHAUSTED", "limit"),
    ("API key not valid. API_KEY_INVALID", "key"),
    ("PineconeApiException (404)", "document search"),
    ("something else", "Failed to generate"),
])
def test_failures_are_explained(message, expected):
    assert expected in core.describe_failure(RuntimeError(message))


def test_key_failures_say_why():
    error = RuntimeError("403 PERMISSION_DENIED. Your API key was reported as leaked.")
    assert "leaked" in core.describe_failure(error)
