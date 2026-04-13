import json
import re

import torch
from transformers import AutoProcessor, AutoModelForCausalLM

import config


class GemmaModel:
    def __init__(self, model_id: str = config.GEMMA_MODEL_ID):
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True)

    def generate_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        max_new_tokens: int = 1024,
    ) -> tuple[str, list[dict]]:
        """
        Generate a response with tool-calling support.

        Returns (raw_text, tool_calls) where tool_calls is a list of
        {"name": str, "arguments": dict} if the model wants to call tools,
        or an empty list if it produced a final text answer.
        """
        inputs = self.processor.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.processor.decode(new_tokens, skip_special_tokens=True)

        tool_calls = self._parse_tool_calls(raw_text)
        return raw_text, tool_calls

    def _parse_tool_calls(self, text: str) -> list[dict]:
        """Parse tool calls from Gemma's output."""
        tool_calls = []

        # Gemma 4 emits tool calls as JSON blocks within the response.
        # Try structured patterns first, then fall back to JSON extraction.
        # Pattern: ```tool_code\n{"name": ..., "arguments": ...}\n```
        pattern = r'```(?:tool_code|python)?\s*\n?(.*?)\n?```'
        blocks = re.findall(pattern, text, re.DOTALL)

        for block in blocks:
            block = block.strip()
            try:
                parsed = json.loads(block)
                if isinstance(parsed, dict) and "name" in parsed:
                    tool_calls.append({
                        "name": parsed["name"],
                        "arguments": parsed.get("arguments", parsed.get("parameters", {})),
                    })
                    continue
            except json.JSONDecodeError:
                pass

            # Try parsing function-call style: func_name(args)
            func_match = re.match(r'(\w+)\((.*)\)', block, re.DOTALL)
            if func_match:
                name = func_match.group(1)
                args_str = func_match.group(2).strip()
                try:
                    args = json.loads(f"{{{args_str}}}") if args_str else {}
                except json.JSONDecodeError:
                    try:
                        args = json.loads(args_str) if args_str else {}
                    except json.JSONDecodeError:
                        args = {"raw": args_str}
                tool_calls.append({"name": name, "arguments": args})

        # Fallback: look for bare JSON objects with "name" and "arguments"
        if not tool_calls:
            json_pattern = r'\{[^{}]*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{[^{}]*\}[^{}]*\}'
            for match in re.finditer(json_pattern, text):
                try:
                    parsed = json.loads(match.group())
                    tool_calls.append({
                        "name": parsed["name"],
                        "arguments": parsed.get("arguments", {}),
                    })
                except json.JSONDecodeError:
                    pass

        return tool_calls
