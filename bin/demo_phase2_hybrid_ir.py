from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from compactpy.retrieval import HybridRetrievalEngine


def test_hybrid_information_retrieval():
    print("==========================================================")
    print("       COMPACTPY PHASE 2: HYBRID IR PIPELINE VERIFIER     ")
    print("==========================================================\n")

    corpus = [
        "Mediscan AI leverages a high-performance FastAPI framework backend setup.",
        "A regular fitness regimen requires hitting the gym consistently six days a week.",
        "The custom OCR pipeline handles image extraction workflows inside python.",
        "New Delhi is experiencing heavy overcast weather patterns today.",
        "Error token context exception thrown inside user_id_v2 initialization loop."
    ]

    query = "FastAPI backend configuration details along with user_id_v2 logs"

    print("⚙️ Spin up integrated sparse arrays and embedding parameters...")
    engine = HybridRetrievalEngine()

    print(f"🔎 Executing Reciprocal Rank Fusion for query: '{query}'")
    results = engine.search_hybrid(query, corpus, top_n=2)

    print("\n🚀 Top Ranked Reciprocal Rank Fusion (RRF) Results:")
    for text, score in results:
        print(f"   • [RRF Score: {score:.5f}] -> \"{text}\"")


if __name__ == "__main__":
    test_hybrid_information_retrieval()