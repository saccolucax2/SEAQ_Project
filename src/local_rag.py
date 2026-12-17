import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PKG_DIR = Path("/workspace/replication_package/rego-policy-miner-main")
IDX_DIR = Path("/workspace/results/local_indexes")
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class LocalRAG:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        IDX_DIR.mkdir(parents=True, exist_ok=True)
        self.model = SentenceTransformer(model_name, device="cpu")
        self.opa_chunks, self.opa_index = self._load_or_build_opa()
        self.examples, self.ex_index = self._load_or_build_examples()

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def _load_or_build_opa(self):
        chunks_path = PKG_DIR / "opa_chunks_clean.json"
        index_path = IDX_DIR / "opa_local.faiss"
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if index_path.exists():
            index = faiss.read_index(str(index_path))
        else:
            texts = [c["embedding_text"] for c in chunks]
            vecs = self._embed(texts)
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            faiss.write_index(index, str(index_path))
        return chunks, index

    def _load_or_build_examples(self):
        ex_path = PKG_DIR / "few_shot_all_taxonomy_rego_prompts.jsonl"
        index_path = IDX_DIR / "examples_local.faiss"
        with open(ex_path, "r", encoding="utf-8") as f:
            examples = [json.loads(line) for line in f if line.strip()]

        if index_path.exists():
            index = faiss.read_index(str(index_path))
        else:
            texts = [f"{ex['request']} {ex.get('context', '')}" for ex in examples]
            vecs = self._embed(texts)
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            faiss.write_index(index, str(index_path))
        return examples, index

    def retrieve_opa_docs(self, query: str, top_k: int = 3) -> list[dict]:
        q_vec = self._embed([query])
        _, indices = self.opa_index.search(q_vec, top_k)
        return [self.opa_chunks[i] for i in indices[0]]

    def retrieve_best_rego_example(self, query: str) -> dict:
        q_vec = self._embed([query])
        _, indices = self.ex_index.search(q_vec, 1)
        return self.examples[indices[0][0]]


if __name__ == "__main__":
    rag = LocalRAG()
    docs = rag.retrieve_opa_docs("Only allow users with role admin to access billing")
    ex = rag.retrieve_best_rego_example("Instructors can notify students about assignments")
    print("Top OPA doc:", docs[0]["title"])
    print("Top Example request:", ex["request"])
