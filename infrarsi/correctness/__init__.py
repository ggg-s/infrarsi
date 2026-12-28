"""Controller-owned correctness gates. No agent-selected policies or tolerances."""


class Violation(ValueError):
    def __init__(self, stage, reason, **details):
        self.failure = {"stage": stage, "reason": reason, **details}
        super().__init__(f"{stage}: {reason}")
