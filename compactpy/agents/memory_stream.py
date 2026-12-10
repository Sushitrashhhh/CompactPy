from dataclasses import dataclass, field


@dataclass
class MemoryStreamAgent:
    """Placeholder for future persistent agent event streams."""

    events: list[str] = field(default_factory=list)

    def append(self, event: str) -> None:
        self.events.append(event)