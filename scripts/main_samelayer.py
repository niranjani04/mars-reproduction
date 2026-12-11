"""Experiment 7 (PREREGISTRATION.md, Amendment 3): run upstream main.py with the autoencoder reading AND
reconstructing the same layer.

Upstream trains the projection to map layer `--layer` onto the last-layer slot (index -1). This wrapper copies
layer `--layer` into that slot right after the embeddings are loaded, so input and target are the same layer.
Upstream code is not modified. Run from the upstream directory, as main.py:
    uv run python ../scripts/main_samelayer.py <main.py arguments> --layer L
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import src.data.utils as U  # noqa: E402

LAYER = int(sys.argv[sys.argv.index("--layer") + 1]) if "--layer" in sys.argv else -1


def _same_layer(loader):
    def wrapped(*a, **k):
        splits = loader(*a, **k)
        if LAYER >= 0:
            for s in splits:
                s["embeddings"][:, -1, :] = s["embeddings"][:, LAYER, :]
        return splits
    return wrapped


print(f"[samelayer] autoencoder input and target: layer {LAYER}", file=sys.stderr)
U._load_embedding_splits = _same_layer(U._load_embedding_splits)
U._load_embedding_midog = _same_layer(U._load_embedding_midog)
sys.argv[0] = "main.py"
runpy.run_path("main.py", run_name="__main__")
