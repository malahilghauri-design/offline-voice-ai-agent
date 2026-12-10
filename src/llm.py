"""Local LLM for the voice agent.

The agent uses a small instruction-tuned model through transformers, the
same stack as the other projects. Answers are kept short (a voice reply
should be one or two sentences), so generation is capped at a small number
of tokens. The model is pluggable: any causal LM on the Hugging Face Hub
works.

Note: torch is imported lazily inside LocalLLM, not at module level, so
importing this module (and running the unit tests, which use stand-ins)
does not need torch installed. The real LLM path still needs it.
"""
SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Answer in one or two short "
    "sentences, in the same language as the user (English or Urdu). "
    "Do not use lists, markdown, or long explanations."
)


class LocalLLM:
    def __init__(self, model_name, dtype="float16", device="cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        torch_dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype
        )
        self.model.to(device)
        self.model.eval()

    def _build_prompt(self, user_text):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"{SYSTEM_PROMPT}\n\nUser: {user_text}\nAssistant:"

    def reply(self, user_text, max_tokens=80):
        import torch

        prompt = self._build_prompt(user_text)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            out[0][ids.shape[1]:], skip_special_tokens=True
        ).strip()
