"""Try LLM providers in order: the cheap one first, the next only when it fails."""
from src.llm.gemini import BudgetExhausted, LLMUnavailable


class FallbackClient:
    provider = "fallback"

    def __init__(self, clients):
        self.clients = list(clients)
        if len(self.clients) < 2:
            raise ValueError("a fallback chain needs at least two providers")
        self.model = " -> ".join(client.model for client in self.clients)
        self.attempts_per_call = len(self.clients)
        self.last_call_status = "unchecked"

    def generate(self, schema, payload, role, budget):
        start = len(budget.events)
        self.last_call_status = "unavailable"
        for client in self.clients:
            try:
                result = client.generate(schema, payload, role, budget)
            except BudgetExhausted:
                raise
            except LLMUnavailable:
                continue
            budget.mark_recovered(start)
            self.last_call_status = "ready"
            return result
        raise LLMUnavailable("every configured LLM provider failed")
