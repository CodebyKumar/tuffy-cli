"""First-run setup for Elastimem's built-in semantic-recall embedder."""

import contextlib
import os
import sys
import tempfile
import warnings

# fastembed's cache dir is named after the Qdrant mirror of the ONNX build; used only
# for the "already downloaded?" check.
_HF_REPO = "qdrant/bge-small-en-v1.5-onnx-q"
_CACHE_SUBDIR = "models--" + _HF_REPO.replace("/", "--")
_DOWNLOAD_SIZE = "~67MB"

# User-level cache next to the memory database so it survives reboots and temp cleanup.
_CACHE_ROOT = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "tuffy",
    "fastembed",
)

_prepared_ready = False   # True once the model is loaded in this process


def configure_env() -> None:
    """Points fastembed at a durable cache dir and silences Hugging Face's
    own console output. Must run before the first embedding call; imported
    for its side effect by src/memory.py, which every consumer (terminal,
    tuffy_core, voice) already imports before a turn can happen.
    """
    os.environ.setdefault("FASTEMBED_CACHE_PATH", _CACHE_ROOT)
    # Progress bars and telemetry from huggingface_hub are console noise for
    # a background subsystem the user never asked about by name; the one
    # line prepare() prints is the whole story it needs to tell.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # fastembed re-enables hf progress bars after a cache-only load, which warns; silence it.
    warnings.filterwarnings(
        "ignore",
        message="Cannot enable progress bars.*",
        category=UserWarning,
        module="huggingface_hub.utils.tqdm",
    )
    os.makedirs(os.environ["FASTEMBED_CACHE_PATH"], exist_ok=True)


def cache_dir() -> str:
    return os.environ.get("FASTEMBED_CACHE_PATH") or os.path.join(
        tempfile.gettempdir(), "fastembed_cache"
    )


def is_downloaded() -> bool:
    """True when the model's files are already on disk, so a load needs no
    network. Deliberately a filesystem check and not a trial load: it has to
    be answerable in offline mode without touching fastembed at all."""
    model_dir = os.path.join(cache_dir(), _CACHE_SUBDIR)
    if not os.path.isdir(model_dir):
        return False
    for root, _dirs, files in os.walk(model_dir):
        if any(f.endswith(".onnx") for f in files):
            return True
    return False


def is_ready() -> bool:
    """True once the model is loaded in this process (no download or load
    will happen on the next embedding call)."""
    return _prepared_ready


@contextlib.contextmanager
def _quiet():
    """Redirects fds 1 and 2 into a throwaway buffer for the duration of the
    load, and hands back the captured text."""
    buffer = tempfile.TemporaryFile(mode="w+")
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    captured = []
    try:
        os.dup2(buffer.fileno(), 1)
        os.dup2(buffer.fileno(), 2)
        yield captured
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        try:
            buffer.seek(0)
            captured.append(buffer.read())
        finally:
            buffer.close()


def _load() -> tuple[bool, str]:
    """Forces elastimem's built-in embedder to load now. Returns (ok,
    captured output). Never raises: elastimem's own contract is that an
    unavailable embedder degrades to FTS5/keyword retrieval, and a startup
    step must not be able to stop Tuffy from starting."""
    # Private elastimem hook (no public one); pinned by test_elastimem_contract.
    from elastimem.retrieval import vectors

    # elastimem latches "unavailable" for the process after a failed load; clear it so
    # switching to an API model (which goes online) gets one retry.
    vectors._model_error = None

    with _quiet() as captured:
        try:
            ok = vectors._builtin() is not None
        except Exception:
            ok = False
    return ok, (captured[0] if captured else "")


def prepare(*, offline: bool, announce=print) -> str:
    """Gets the embedder into whatever state the current network mode allows,
    exactly once per process, at a moment where printing a line is safe.
    """
    global _prepared_ready
    configure_env()

    if _prepared_ready:
        return "ready"
    if os.environ.get("TUFFY_SKIP_EMBEDDER_PREWARM") == "1":
        return "disabled"

    cached = is_downloaded()

    if offline:
        # HF_HUB_OFFLINE is what fastembed honors, so this also covers later lazy loads.
        os.environ["HF_HUB_OFFLINE"] = "1"
        if not cached:
            announce(
                "Semantic memory recall is off in offline mode until its embedding model "
                f"({_DOWNLOAD_SIZE}) has been downloaded once online - using keyword search for now."
            )
            return "skipped-offline"
    else:
        # Coming back online re-enables downloads for the rest of the
        # session (see cmd_network in src/cli/commands.py).
        os.environ.pop("HF_HUB_OFFLINE", None)
        if not cached:
            announce(
                f"Preparing memory recall: downloading the embedding model once ({_DOWNLOAD_SIZE}). "
                "This happens on first run only."
            )

    ok, captured = _load()
    if not ok:
        first_line = next((l for l in captured.splitlines() if l.strip()), "")
        detail = f" ({first_line.strip()})" if first_line else ""
        announce(
            f"Memory embedding model unavailable{detail} - falling back to keyword search."
        )
        return "unavailable"

    _prepared_ready = True
    if not cached:
        announce("Memory embedding model ready.")
        return "downloaded"
    return "ready"
