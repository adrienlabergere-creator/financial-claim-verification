"""Neural verifiers: a fine-tuned encoder and an LLM read in one forward pass."""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from src.preprocessing import Example

INSTRUCTION = ("You check claims about company annual reports. Use only the passages. "
               "Recompute the number if needed. Answer True or False.")


def to_prompt(example: Example) -> str:
    """User message shown to the LLM."""
    passages = example.evidence or "(no passage)"
    return f"{INSTRUCTION}\n\nPassages:\n{passages}\n\nClaim: {example.claim}\n\nIs the claim true?"


class EncoderVerifier(nn.Module):
    """ModernBERT with a two-class head on (claim, passages)."""

    def __init__(self, name: str, max_length: int) -> None:
        """Load the pre-trained encoder with a new classification head."""
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, dtype=torch.float32)
        self.max_length = max_length

    def forward(self, examples: list[Example]) -> torch.Tensor:
        """Return logits of shape (batch, 2), ordered (REFUTED, SUPPORTED)."""
        batch = self.tokenizer([e.claim for e in examples], [e.evidence for e in examples], padding=True,
                               truncation="only_second", max_length=self.max_length, return_tensors="pt")
        return self.model(**batch.to(self.model.device)).logits

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Weights to save."""
        return self.model.state_dict()


class LLMVerifier(nn.Module):
    """Causal LM whose decision is a softmax over the next tokens 'True' and 'False'."""

    def __init__(self, name: str, max_length: int, lora_rank: int = 0, load_in_4bit: bool = True) -> None:
        """Load the LLM, optionally in 4 bits and with LoRA adapters (rank 0 means zero-shot)."""
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.padding_side = "left"
        kwargs: dict = {"dtype": torch.float16 if torch.cuda.is_available() else torch.bfloat16}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
            kwargs["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
        if lora_rank:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            if "quantization_config" in kwargs:
                self.model = prepare_model_for_kbit_training(self.model)
            targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            self.model = get_peft_model(self.model, LoraConfig(r=lora_rank, lora_alpha=lora_rank, lora_dropout=0.0,
                                                               target_modules=targets, task_type="CAUSAL_LM"))
            if "quantization_config" not in kwargs:  # recompute activations to save GPU memory
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self.model.enable_input_require_grads()
        self.max_length = max_length
        self.answer_ids = [self._single_token("False"), self._single_token("True")]

    def _single_token(self, word: str) -> int:
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"'{word}' is not a single token")
        return ids[0]

    def _render(self, example: Example) -> str:
        """Chat prompt in non-thinking mode; passages are cut so that the claim always remains."""
        tokens = self.tokenizer.encode(example.evidence, add_special_tokens=False)
        room = self.max_length - 250
        if len(tokens) > room:
            example = Example(example.id, example.claim, self.tokenizer.decode(tokens[:room]), example.label)
        return self.tokenizer.apply_chat_template([{"role": "user", "content": to_prompt(example)}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def forward(self, examples: list[Example]) -> torch.Tensor:
        """Return logits of shape (batch, 2), ordered (REFUTED, SUPPORTED)."""
        batch = self.tokenizer([self._render(e) for e in examples], padding=True, add_special_tokens=False,
                               return_tensors="pt").to(self.model.device)
        logits = self.model(**batch, logits_to_keep=1).logits[:, -1]
        return logits[:, self.answer_ids].float()

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Weights to save (LoRA adapters only)."""
        return {n: p for n, p in self.model.named_parameters() if p.requires_grad}


def build_verifier(config: dict, zero_shot: bool = False) -> EncoderVerifier | LLMVerifier:
    """Create a verifier from a section of configs/config.yaml."""
    if config["kind"] == "encoder":
        return EncoderVerifier(config["name"], config["max_length"])
    rank = 0 if zero_shot else config["lora_rank"]
    return LLMVerifier(config["name"], config["max_length"], rank, config["load_in_4bit"])
