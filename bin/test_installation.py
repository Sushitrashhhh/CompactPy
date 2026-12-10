from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from compactpy import count_tokens


def main():
    print("CompactPy installation check OK")
    print(count_tokens("FastAPI backend for Mediscan AI"))


if __name__ == "__main__":
    main()