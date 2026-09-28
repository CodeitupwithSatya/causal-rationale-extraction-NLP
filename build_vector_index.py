"""
build_vector_index.py

Converts the text of each overlapping conversational chunk into a dense vector
embedding and stores it in a FAISS index for rapid semantic similarity search.

Model: 'all-MiniLM-L6-v2' (Accelerated via CUDA / PyTorch GPU).

Checkpointed: embeds in batches and saves partial progress to a .npy file as
it goes, so a crash/interruption resumes from the last saved batch without
losing work.
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Increased batch size for GPU parallelization
BATCH_SIZE = 512
CHECKPOINT_PATH_SUFFIX = ".embeddings_checkpoint.npy"
PROGRESS_PATH_SUFFIX = ".embeddings_progress.txt"


def load_chunks(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def embed_with_checkpointing(model: SentenceTransformer, texts: list[str], output_index: str) -> np.ndarray:
    checkpoint_path = Path(output_index + CHECKPOINT_PATH_SUFFIX)
    progress_path = Path(output_index + PROGRESS_PATH_SUFFIX)

    n = len(texts)
    dim = model.get_sentence_embedding_dimension()

    if checkpoint_path.exists() and progress_path.exists():
        embeddings = np.load(checkpoint_path)
        done = int(progress_path.read_text().strip())
        print(f"Resuming from checkpoint: {done}/{n} already embedded.")
    else:
        embeddings = np.zeros((n, dim), dtype="float32")
        done = 0

    start_time = time.time()
    while done < n:
        batch_end = min(done + BATCH_SIZE, n)
        batch = texts[done:batch_end]
        
        # Runs on GPU automatically when model is placed on CUDA
        batch_embeddings = model.encode(
            batch, 
            batch_size=BATCH_SIZE, 
            show_progress_bar=False,
            convert_to_numpy=True
        )
        embeddings[done:batch_end] = batch_embeddings
        done = batch_end

        # Save checkpoint to disk
        np.save(checkpoint_path, embeddings)
        progress_path.write_text(str(done))

        if done % (BATCH_SIZE * 10) == 0 or done == n:
            elapsed = time.time() - start_time
            rate = (done - (int(progress_path.read_text().strip()) if done == batch_end and 'done' not in locals() else 0)) / elapsed if elapsed > 0 else 0
            eta_seconds = (n - done) / rate if rate > 0 else 0
            print(f"  {done}/{n} embedded ({rate:.1f}/sec, ETA {eta_seconds/60:.1f} min)")

    return embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--output-index", required=True)
    parser.add_argument("--output-meta", required=True)
    args = parser.parse_args()

    # 1. Device detection and verification
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Torch CUDA available: {torch.cuda.is_available()}")
    if device == "cuda":
        print(f"Active GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.1f} MB")
    else:
        print("WARNING: CUDA device not detected. Falling back to CPU.")

    print("Loading chunks...")
    chunks = load_chunks(args.chunks)
    texts = [chunk["text"] for chunk in chunks]

    metadata = [
        {
            "faiss_id": i,
            "chunk_id": chunk["chunk_id"],
            "transcript_id": chunk["transcript_id"],
            "start_turn": chunk["start_turn_index"],
            "end_turn": chunk["end_turn_index"],
            "intent": chunk["intent"],
            "label_escalation": chunk["label_escalation"],
            "label_refund": chunk["label_refund"],
            "label_churn": chunk["label_churn"],
        }
        for i, chunk in enumerate(chunks)
    ]

    print(f"Loaded {len(texts)} chunks. Initializing MiniLM on {device.upper()}...")
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    print("Generating embeddings (checkpointed - safe to interrupt and resume)...")
    embeddings = embed_with_checkpointing(model, texts, args.output_index)

    # Format layout for FAISS
    embeddings = np.ascontiguousarray(embeddings.astype("float32"))
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print("Saving FAISS index and metadata...")
    faiss.write_index(index, args.output_index)
    Path(args.output_meta).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Clean up checkpoint files upon complete indexing
    Path(args.output_index + CHECKPOINT_PATH_SUFFIX).unlink(missing_ok=True)
    Path(args.output_index + PROGRESS_PATH_SUFFIX).unlink(missing_ok=True)

    print(f"Done. Indexed {index.ntotal} vectors of dimension {dimension}.")


if __name__ == "__main__":
    main()