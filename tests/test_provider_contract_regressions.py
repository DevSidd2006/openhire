"""Regression coverage for provider contracts enforced by the CI type checks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.interview_mediator.agent import InterviewMediatorAgent, ResponseAnalysis
from providers.audio.edge import EdgeTextToSpeech
from providers.base import LLMTransientError, SpeechPermanentError, SpeechTransientError
from providers.embeddings.gemini import GeminiEmbeddingProvider
from providers.llm.openai import OpenAIProvider


@pytest.mark.asyncio
async def test_openai_empty_content_is_retryable():
    provider = object.__new__(OpenAIProvider)
    provider.model = "test-model"
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
        )
    )
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    with pytest.raises(LLMTransientError, match="empty content"):
        await provider.generate("test prompt")


@pytest.mark.parametrize("embeddings", [None, [], [SimpleNamespace(values=None)]])
def test_gemini_rejects_missing_embedding_values(embeddings):
    with pytest.raises(ValueError, match="embedding"):
        GeminiEmbeddingProvider._vectors(
            SimpleNamespace(embeddings=embeddings), expected=1
        )


@pytest.mark.asyncio
async def test_gemini_batch_preserves_one_content_per_text():
    provider = object.__new__(GeminiEmbeddingProvider)
    provider.model = "test-model"
    embed_content = AsyncMock(
        return_value=SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0]), SimpleNamespace(values=[2.0])]
        )
    )
    provider.client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    )

    assert await provider.embed_batch(["first", "second"]) == [[1.0], [2.0]]
    contents = embed_content.call_args.kwargs["contents"]
    assert [content.parts[0].text for content in contents] == ["first", "second"]


@pytest.mark.asyncio
async def test_gemini_empty_batch_does_not_call_sdk():
    provider = object.__new__(GeminiEmbeddingProvider)
    assert await provider.embed_batch([]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ValueError("invalid voice"), SpeechPermanentError),
        (RuntimeError("connection lost"), SpeechTransientError),
    ],
)
async def test_edge_preserves_permanent_and_transient_failures(
    monkeypatch, error, expected
):
    import edge_tts

    def communicate(**kwargs):
        raise error

    monkeypatch.setattr(edge_tts, "Communicate", communicate)
    with pytest.raises(expected):
        await EdgeTextToSpeech().synthesize("test speech")


@pytest.mark.asyncio
async def test_mediator_passes_json_schema_and_validates_response():
    data = {
        "clarity": 8,
        "completeness": 7,
        "relevance": 9,
        "strengths": ["Specific example"],
        "areas_for_improvement": ["Add context"],
        "suggested_followup": "What changed?",
    }
    generate_structured = AsyncMock(return_value=data)
    agent = InterviewMediatorAgent(
        llm_provider=SimpleNamespace(generate_structured=generate_structured)
    )

    result = await agent.analyze_response("Candidate", "Question", "Answer", "Python")
    assert isinstance(result, ResponseAnalysis)
    assert result.clarity == 8
    assert (
        generate_structured.call_args.kwargs["schema"]
        == ResponseAnalysis.model_json_schema()
    )
