import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import llm
from api.agent.agent import RouterOutput, all_tools


@pytest.fixture
def fake_endpoint(monkeypatch):
    """A local stand-in for the hosted API that records each request body."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            reply = json.dumps(
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '{"selected_tools": ["citation_graph"]}',
                            },
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "NVIDIA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield seen
    server.shutdown()
    server.server_close()


def test_agent_call_sends_model_tools_and_reasoning_off(fake_endpoint):
    model = llm.make_llm(api_key="test", max_tokens=4096).bind_tools(all_tools)
    model.invoke("hello")

    body = fake_endpoint[0]
    assert body["model"] == llm.LLM_MODEL
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert {t["function"]["name"] for t in body["tools"]} == {t.name for t in all_tools}


def test_router_call_parses_structured_output(fake_endpoint):
    model = llm.make_llm(api_key="test").with_structured_output(RouterOutput)
    decision = asyncio.run(model.ainvoke("who cites this paper?"))

    assert decision.selected_tools == ["citation_graph"]
    assert fake_endpoint[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" in fake_endpoint[0]
