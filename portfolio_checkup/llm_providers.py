"""三家 LLM 的統一介面：帶工具的對話（function calling）與網路搜尋。

API key 讀環境變數；模型可用環境變數覆蓋（ANTHROPIC_MODEL / OPENAI_MODEL / GEMINI_MODEL）。
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .llm_tools import TOOL_SPECS, PortfolioTools, ToolError

MAX_TOOL_ROUNDS = 8


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: str
    is_error: bool = False


@dataclass
class ChatResult:
    text: str
    provider: str
    model: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


def run_tool(tools: PortfolioTools, name: str, args: dict, log: list[ToolCallRecord]) -> tuple[str, bool]:
    try:
        result, is_error = tools.call(name, args), False
    except (ToolError, TypeError, ValueError) as e:
        result, is_error = f"錯誤：{e}", True
    log.append(ToolCallRecord(name, args, result, is_error))
    return result, is_error


class Provider(ABC):
    label: str
    default_model: str
    key_envs: tuple[str, ...]
    model_env: str

    def __init__(self, api_key: str, model: str | None = None):
        self.api_key = api_key
        self.model = model or os.environ.get(self.model_env) or self.default_model

    @abstractmethod
    def chat(self, system: str, history: list[dict], user_msg: str, tools: PortfolioTools) -> ChatResult:
        """history 為先前回合的 [{"role": "user"|"assistant", "content": str}]。"""

    @abstractmethod
    def web_search(self, prompt: str) -> str:
        """啟用該家的網路搜尋工具，回傳最終文字回答。"""


class AnthropicProvider(Provider):
    label = "Claude"
    default_model = "claude-opus-5-5"
    key_envs = ("ANTHROPIC_API_KEY",)
    model_env = "ANTHROPIC_MODEL"
    # 遭安全分類器拒絕時由伺服器自動改用備援模型
    _fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    def __init__(self, api_key, model=None):
        super().__init__(api_key, model)
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)

    def _create(self, **kwargs):
        return self.client.beta.messages.create(
            model=self.model, max_tokens=16000, output_config={"effort": "medium"}, **self._fallback, **kwargs)

    @staticmethod
    def _text(response) -> str:
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def chat(self, system, history, user_msg, tools):
        specs = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"],
                  "strict": True} for t in TOOL_SPECS]
        messages = [*history, {"role": "user", "content": user_msg}]
        log: list[ToolCallRecord] = []
        for _ in range(MAX_TOOL_ROUNDS):
            response = self._create(system=system, tools=specs, messages=messages)
            if response.stop_reason == "refusal":
                return ChatResult("模型拒絕回答這個問題。", self.label, self.model, log)
            if response.stop_reason != "tool_use":
                return ChatResult(self._text(response), self.label, self.model, log)
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    out, err = run_tool(tools, block.name, dict(block.input), log)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": out,
                                    "is_error": err})
            messages.append({"role": "user", "content": results})
        return ChatResult("工具呼叫次數超過上限，請把問題拆小一點再問。", self.label, self.model, log)

    def web_search(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        tools = [{"type": "web_search_20260318", "name": "web_search", "max_uses": 5}]
        container = None
        for _ in range(6):
            extra = {"container": container} if container else {}
            response = self._create(tools=tools, messages=messages, **extra)
            if getattr(response, "container", None):
                container = response.container.id
            if response.stop_reason != "pause_turn":
                return self._text(response)
            messages.append({"role": "assistant", "content": response.content})
        raise RuntimeError("網路搜尋多次暫停仍未完成")


class OpenAIProvider(Provider):
    label = "OpenAI"
    default_model = "gpt-6.3-astra"
    key_envs = ("OPENAI_API_KEY",)
    model_env = "OPENAI_MODEL"

    def __init__(self, api_key, model=None):
        super().__init__(api_key, model)
        import openai
        self.client = openai.OpenAI(api_key=api_key)

    def chat(self, system, history, user_msg, tools):
        specs = [{"type": "function", "name": t["name"], "description": t["description"],
                  "parameters": t["parameters"], "strict": True} for t in TOOL_SPECS]
        log: list[ToolCallRecord] = []
        response = self.client.responses.create(
            model=self.model, instructions=system, tools=specs,
            input=[*history, {"role": "user", "content": user_msg}])
        for _ in range(MAX_TOOL_ROUNDS):
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                return ChatResult(response.output_text.strip(), self.label, self.model, log)
            outputs = []
            for c in calls:
                try:
                    args = json.loads(c.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                out, _ = run_tool(tools, c.name, args, log)
                outputs.append({"type": "function_call_output", "call_id": c.call_id, "output": out})
            response = self.client.responses.create(
                model=self.model, instructions=system, tools=specs,
                previous_response_id=response.id, input=outputs)
        return ChatResult("工具呼叫次數超過上限，請把問題拆小一點再問。", self.label, self.model, log)

    def web_search(self, prompt):
        response = self.client.responses.create(model=self.model, tools=[{"type": "web_search"}], input=prompt)
        return response.output_text.strip()


class GeminiProvider(Provider):
    label = "Gemini"
    default_model = "gemini-3.8-flash"
    key_envs = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    model_env = "GEMINI_MODEL"

    def __init__(self, api_key, model=None):
        super().__init__(api_key, model)
        from google import genai
        self.client = genai.Client(api_key=api_key)

    def chat(self, system, history, user_msg, tools):
        from google.genai import types
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in TOOL_SPECS])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in history]
        contents.append(types.Content(role="user", parts=[types.Part(text=user_msg)]))
        log: list[ToolCallRecord] = []
        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
            calls = response.function_calls or []
            if not calls:
                return ChatResult((response.text or "").strip(), self.label, self.model, log)
            contents.append(response.candidates[0].content)
            parts = []
            for fc in calls:
                out, _ = run_tool(tools, fc.name, dict(fc.args or {}), log)
                parts.append(types.Part.from_function_response(name=fc.name, response={"result": out}, id=fc.id))
            contents.append(types.Content(role="user", parts=parts))
        return ChatResult("工具呼叫次數超過上限，請把問題拆小一點再問。", self.label, self.model, log)

    def web_search(self, prompt):
        from google.genai import types
        config = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
        response = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
        return (response.text or "").strip()


PROVIDERS: dict[str, type[Provider]] = {p.label: p for p in (AnthropicProvider, OpenAIProvider, GeminiProvider)}

# 介面下拉選單的建議值；使用者仍可自行輸入其他模型 ID
SUGGESTED_MODELS = {
    "Claude": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    "OpenAI": ["gpt-6.3-astra"],
    "Gemini": ["gemini-3.8-flash", "gemini-3.6-flash"],
}


def _key_for(cls: type[Provider]) -> str | None:
    return next((os.environ[k] for k in cls.key_envs if os.environ.get(k)), None)


def available_providers() -> list[str]:
    """回傳已設定 API key 的 provider 名稱。"""
    return [name for name, cls in PROVIDERS.items() if _key_for(cls)]


def get_provider(name: str, model: str | None = None) -> Provider:
    cls = PROVIDERS[name]
    key = _key_for(cls)
    if not key:
        raise RuntimeError(f"未設定 {' 或 '.join(cls.key_envs)} 環境變數")
    return cls(key, model)
