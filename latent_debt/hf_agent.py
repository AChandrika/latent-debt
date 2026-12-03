"""Agent that runs a Hugging Face model directly (optionally with a LoRA adapter).

Unlike llm_agent.py (which talks to Ollama), this loads the model in Python, so it can run a
model you fine-tuned. It sees one day at a time, in the same format as the training data.
"""

from __future__ import annotations

import random

from .text_wrapper import PROMPTS, parse_action, render


def _device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class HFAgent:
    def __init__(self, model: str = "Qwen/Qwen2.5-0.5B-Instruct", adapter: str | None = None,
                 prompt: str = "v1", max_new_tokens: int = 12):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = _device()
        dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(adapter or model)
        net = AutoModelForCausalLM.from_pretrained(model, dtype=dtype)
        if adapter:
            from peft import PeftModel
            net = PeftModel.from_pretrained(net, adapter)
        self.model = net.to(self.device).eval()
        self.system_prompt = PROMPTS[prompt]
        self.max_new_tokens = max_new_tokens
        self.reset()

    def reset(self) -> None:
        self.transcript: list[dict] = []

    def __call__(self, obs: dict, rng: random.Random) -> str:
        import torch

        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": render(obs)}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        reply = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_action(reply)
        action = parsed or "ship_feature"
        self.transcript.append({"day": obs["day"], "reply": reply, "action": action, "parsed": parsed is not None})
        return action
