from dataclasses import dataclass, field


@dataclass
class SummaryBufferManager:
    """Placeholder for future rolling summary windows."""

    summaries: list[str] = field(default_factory=list)

    def add_summary(self, summary: str) -> None:
        self.summaries.append(summary)