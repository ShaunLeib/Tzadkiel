from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """Abstract interface for all LLM providers."""

    @abstractmethod
    def complete(self, prompt: str, temperature: float = 0.2) -> str:
        """Send a prompt and return the response text."""
