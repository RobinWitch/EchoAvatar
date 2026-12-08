"""Custom `verl` RLHFDataset subclass that randomly samples a dance style system prompt."""

import random

from verl.utils.dataset.rl_dataset import RLHFDataset


SYSTEM_PROMPTS = [
    "You are a Hiphop style dancer.",
    "You are a Krumping style dancer.",
    "You are a Popping style dancer.",
    "You are a Locking style dancer.",
    "You are a Jazz style dancer.",
    "You are a Charleston style dancer.",
    "You are a Tapping style dancer.",
    "You are a Casual style dancer.",
]


class RandomSystemPromptDataset(RLHFDataset):
    """Prepends a randomly sampled dance-style system prompt when building prompt messages."""

    def _build_messages(self, example: dict):
        messages = super()._build_messages(example)
        has_system = any(msg.get("role") == "system" for msg in messages)
        if not has_system:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": random.choice(SYSTEM_PROMPTS),
                },
            )
        return messages
