"""Gemma 2B model wrapper with vanilla attention window."""

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
import config
import torch


class GemmaBackbone:
    """Wrapper for Gemma 2B with 8k vanilla window."""

    def __init__(self):
        """Initialize Gemma 2B model and tokenizer."""
        self.model_name = config.BACKBONE_MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.max_context_len = self._get_model_max_context_len()

    def _get_model_max_context_len(self) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ("n_positions", "max_position_embeddings", "n_ctx"):
            value = getattr(cfg, attr, None) if cfg is not None else None
            if isinstance(value, int) and value > 0:
                return value

        tokenizer_max = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tokenizer_max, int) and 0 < tokenizer_max < 10_000_000:
            return tokenizer_max

        return config.VANILLA_WINDOW_SIZE

    def _clamp_to_model_max_len(self, inputs: dict) -> dict:
        input_ids = inputs.get("input_ids")
        if input_ids is None:
            return inputs

        max_len = int(self.max_context_len)
        if input_ids.shape[1] <= max_len:
            return inputs

        inputs["input_ids"] = input_ids[:, -max_len:]
        if "attention_mask" in inputs and inputs["attention_mask"] is not None:
            inputs["attention_mask"] = inputs["attention_mask"][:, -max_len:]
        if "position_ids" in inputs and inputs["position_ids"] is not None:
            inputs["position_ids"] = inputs["position_ids"][:, -max_len:]
        return inputs

    def _safe_generation_params(self, requested_max_new_tokens: int) -> tuple[int, int]:
        """
        Compute safe (max_input_len, max_new_tokens) so that
        max_input_len + max_new_tokens <= model max context length.
        """
        max_positions = int(self.max_context_len)
        requested = int(requested_max_new_tokens)
        if requested <= 0:
            return max_positions, 0

        # Keep at least 1 token of prompt.
        max_new_tokens = min(requested, max(1, max_positions - 1))
        max_input_len = max(1, max_positions - max_new_tokens)
        return max_input_len, max_new_tokens

    def generate(
        self,
        context_tokens: List[str],
        max_new_tokens: int = 100,
        temperature: float = 0.7
    ) -> str:
        """
        Generate text from context.

        Args:
            context_tokens: Context tokens (up to 8k)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        max_input_len, max_new_tokens = self._safe_generation_params(max_new_tokens)

        context_text = " ".join(context_tokens[:config.VANILLA_WINDOW_SIZE])

        inputs = self.tokenizer(
            context_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_len
        )
        inputs = self._clamp_to_model_max_len(inputs)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True
        )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text

    def answer_question(
        self,
        question: str,
        context_tokens: List[str]
    ) -> str:
        """
        Answer question given context.

        Args:
            question: Question string
            context_tokens: Context tokens

        Returns:
            Answer text
        """
        max_input_len, max_new_tokens = self._safe_generation_params(150)

        context_text = " ".join(context_tokens[:config.VANILLA_WINDOW_SIZE])
        question_suffix = f"Question: {question}\n\nAnswer:"

        # Use pair tokenization so truncation preferentially removes context, not the question.
        inputs = self.tokenizer(
            context_text,
            question_suffix,
            return_tensors="pt",
            truncation="only_first",
            max_length=max_input_len
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            do_sample=True
        )

        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split("Answer:")[-1].strip()
        return answer

    def answer_questions_batch(
        self,
        questions: List[str],
        context_tokens_list: List[List[str]],
        max_new_tokens: int = 150,
        temperature: float = 0.3,
        batch_size: int = 8,
    ) -> List[str]:
        """
        Answer multiple questions in batches for speed.
        """
        if len(questions) != len(context_tokens_list):
            raise ValueError("questions and context_tokens_list must have same length")
        if not questions:
            return []

        answers: List[str] = []
        max_input_len, max_new_tokens = self._safe_generation_params(max_new_tokens)

        for start in range(0, len(questions), max(1, int(batch_size))):
            end = min(len(questions), start + max(1, int(batch_size)))

            contexts = [" ".join(ctx[: config.VANILLA_WINDOW_SIZE]) for ctx in context_tokens_list[start:end]]
            suffixes = [f"Question: {q}\n\nAnswer:" for q in questions[start:end]]

            inputs = self.tokenizer(
                contexts,
                suffixes,
                return_tensors="pt",
                padding=True,
                truncation="only_first",
                max_length=max_input_len,
            )
            inputs = self._clamp_to_model_max_len(inputs)

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for text in decoded:
                ans = text.split("Answer:")[-1].strip()
                answers.append(ans)

        return answers
