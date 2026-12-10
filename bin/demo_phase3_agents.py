from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from compactpy.agents import MemoryStreamAgent, SummaryBufferManager


def run_step3_agents_demo():
    print("=== [Phase 3] Testing Agent Memory Placeholders ===")

    memory_stream = MemoryStreamAgent()
    summary_buffer = SummaryBufferManager()

    memory_stream.append("FastAPI backend selected for Mediscan AI.")
    memory_stream.append("OCR pipeline scheduled for extraction tasks.")
    summary_buffer.add_summary("Current architecture uses a compact memory stack.")

    print(f"Stream events: {memory_stream.events}")
    print(f"Summaries: {summary_buffer.summaries}")


if __name__ == "__main__":
    run_step3_agents_demo()