"""
services package — shared LLM singleton used by all service modules.

Import with:
    from services import LLM
"""
import os
from dotenv import load_dotenv

from llm import make_llm

load_dotenv()

LLM = make_llm(
    api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0.1
)
