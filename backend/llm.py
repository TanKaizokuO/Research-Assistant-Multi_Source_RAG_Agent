"""
llm.py — The one place that names the hosted LLM and how to reach it.

Every module that needs a chat model builds it with `make_llm`, so moving to
another model is a change to this file.
"""
from langchain_openai import ChatOpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
LLM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

# The model reasons by default, and reasoning tokens count towards max_tokens.
# Turn it off so a capped reply is spent on the answer itself.
LLM_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def make_llm(api_key: str | None, **kwargs) -> ChatOpenAI:
    """Build a chat client for the hosted model. Extra kwargs go to ChatOpenAI."""
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=NVIDIA_BASE_URL,
        api_key=api_key,
        extra_body=LLM_EXTRA_BODY,
        **kwargs,
    )
