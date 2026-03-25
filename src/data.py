from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Iterable


@dataclass(frozen=True)
class Fact:
    subject: str
    answer: str  # Keep the leading space for GPT-style tokenizers.


FACTS: list[Fact] = [
    Fact("France", " Paris"),
    Fact("Italy", " Rome"),
    Fact("Germany", " Berlin"),
    Fact("Spain", " Madrid"),
    Fact("Portugal", " Lisbon"),
    Fact("Japan", " Tokyo"),
    Fact("China", " Beijing"),
    Fact("Russia", " Moscow"),
    Fact("Egypt", " Cairo"),
    Fact("Canada", " Ottawa"),
    Fact("Sweden", " Stockholm"),
    Fact("Norway", " Oslo"),
    Fact("Poland", " Warsaw"),
    Fact("Cuba", " Havana"),
    Fact("Peru", " Lima"),
    Fact("Chile", " Santiago"),
    Fact("Greece", " Athens"),
    Fact("Austria", " Vienna"),
]


def is_single_token(model, text: str) -> bool:
    token_ids = model.tokenizer.encode(text, add_special_tokens=False)
    return len(token_ids) == 1


def filter_compatible_facts(model, facts: Iterable[Fact]) -> list[Fact]:
    """Keep only facts whose answer is a single token for the chosen model."""
    return [fact for fact in facts if is_single_token(model, fact.answer)]


def build_clean_corrupt_pairs(
    model,
    max_subjects: int = 14,
    max_pairs: int = 24,
    seed: int = 42,
) -> list[dict]:
    """
    Build ordered clean/corrupted prompt pairs for a subject -> attribute retrieval task.

    Example:
        clean:    "The capital of France is"
        corrupt:  "The capital of Italy is"

    Metric target on the corrupted run is the clean answer token vs the corrupted answer token.
    This lets us quantify how much patching restores the clean fact.
    """
    facts = filter_compatible_facts(model, FACTS)
    if len(facts) < 4:
        raise ValueError(
            "Not enough single-token facts survived tokenization. Add more facts or switch model."
        )

    rng = random.Random(seed)
    facts = facts[:]
    rng.shuffle(facts)
    facts = facts[:max_subjects]

    all_pairs: list[dict] = []
    for clean_fact in facts:
        for corrupt_fact in facts:
            if clean_fact.subject == corrupt_fact.subject:
                continue
            clean_answer_id = model.tokenizer.encode(clean_fact.answer, add_special_tokens=False)[0]
            corrupt_answer_id = model.tokenizer.encode(corrupt_fact.answer, add_special_tokens=False)[0]
            all_pairs.append(
                {
                    "clean_subject": clean_fact.subject,
                    "corrupt_subject": corrupt_fact.subject,
                    "clean_answer": clean_fact.answer,
                    "corrupt_answer": corrupt_fact.answer,
                    "clean_answer_id": clean_answer_id,
                    "corrupt_answer_id": corrupt_answer_id,
                    "clean_prompt": f"The capital of {clean_fact.subject} is",
                    "corrupt_prompt": f"The capital of {corrupt_fact.subject} is",
                }
            )

    rng.shuffle(all_pairs)
    return all_pairs[:max_pairs]
