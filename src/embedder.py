"""First-run setup for Elastimem's built-in semantic-recall embedder.

Elastimem wires its own embedder (BAAI/bge-small-en-v1.5, served as ONNX via
fastembed) whenever the host supplies none - which Tuffy deliberately does,
so recall quality needs no API key. That embedder loads lazily, on the first
actual embedding call, and in Tuffy the first embedding call is the memory
retrieval src/cli/turn.py runs at the very start of every turn
(mem.build_context). Left alone, that means the model's one-time ~67MB
download from Hugging Face happens:

  - mid-turn, behind the spinner, with huggingface_hub's own tqdm bars and
    hf_xet's "unauthenticated requests" warning writing straight into the
    terminal rows the renderer owns - which is what shredded the
    "You ❯"/"AI ❯" alternation into interleaved progress bars;
  - before the provider call, so a turn that could never succeed (expired
    API key -> 401) still paid the whole download first;
  - over the network even in offline mode, where nothing else is allowed to
    touch it (see src/network_mode.py);
  - into fastembed's default cache directory, which is the system TEMP dir
    (tempfile.gettempdir()/fastembed_cache) - wiped by OS cleanup, so the
    same download comes back days later as if it had never happened.

This module owns all four fixes: a stable cache location, silenced
third-party output, an explicit announced prewarm at startup (and on
'/network online'), and a hard network gate when offline.
"""

import contextlib
import os
import sys
import tempfile
import warnings

# fastembed's registry entry for the model elastimem asks for: the ONNX
# build lives in a Qdrant-published mirror, not under the BAAI org, so the
# on-disk cache directory is named after that repo. Only used for the
# "is it already downloaded?" check - the model itself is always named by
# elastimem, never here.
_HF_REPO = "qdrant/bge-small-en-v1.5-onnx-q"
_CACHE_SUBDIR = "models--" + _HF_REPO.replace("/", "--")
_DOWNLOAD_SIZE = "~67MB"

# Kept beside the memory database rather than under the repo's data/ dir or
# fastembed's tempdir default: this is a user-level cache (one download
# serves every Tuffy checkout on the machine), and it must survive reboots
# and OS temp cleanup or the "one-time" download stops being one-time.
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

    A user-set FASTEMBED_CACHE_PATH still wins - someone who already has the
    model cached elsewhere shouldn't be made to re-download it.
    """
    os.environ.setdefault("FASTEMBED_CACHE_PATH", _CACHE_ROOT)
    # Progress bars and telemetry from huggingface_hub are console noise for
    # a background subsystem the user never asked about by name; the one
    # line prepare() prints is the whole story it needs to tell.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # fastembed unconditionally calls huggingface_hub.enable_progress_bars()
    # after a cache-only load attempt, and huggingface_hub answers that with a
    # UserWarning because the env var above outranks it. Harmless, but it
    # would print into the terminal from whatever code path happened to
    # trigger a lazy load - the exact noise this module exists to prevent.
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
    load, and hands back the captured text.

    fd-level rather than contextlib.redirect_stdout: hf_xet's downloader and
    tqdm write to the file descriptor from outside Python's sys.stdout
    object, so a Python-level redirect leaves exactly the output that
    corrupts the CLI display. Captured (not discarded) so a failure can be
    explained instead of vanishing."""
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
    from elastimem import default_embedder

    # elastimem latches "embedder unavailable" for the whole process on the
    # first failed load, which is right for its own lazy path (don't retry a
    # 130MB download on every recall) but wrong for ours: the usual reason
    # our load fails is a gated/absent network, and '/network online' is
    # exactly the event that makes a retry worth one attempt. Cleared only
    # here, immediately before a deliberate, user-visible load.
    default_embedder._unavailable = False

    with _quiet() as captured:
        try:
            vector = default_embedder.embed_query("warmup")
            ok = bool(vector)
        except Exception:
            ok = False
    return ok, (captured[0] if captured else "")


def prepare(*, offline: bool, announce=print) -> str:
    """Gets the embedder into whatever state the current network mode allows,
    exactly once per process, at a moment where printing a line is safe.

    Returns one of:
      'ready'          - loaded and usable (semantic recall on)
      'downloaded'     - same, but a first-run download happened just now
      'skipped-offline'- offline with nothing cached; network gated off,
                         retrieval stays on FTS5/keyword search
      'unavailable'    - load failed; same keyword-search fallback
      'disabled'       - TUFFY_SKIP_EMBEDDER_PREWARM=1; nothing touched, so
                         elastimem's own lazy load still applies if a turn
                         runs (used by the test suite, where no turn does)

    `announce` takes one already-formatted line (main.py passes a colored
    printer); nothing else in this module writes to the terminal.
    """
    global _prepared_ready
    configure_env()

    if _prepared_ready:
        return "ready"
    if os.environ.get("TUFFY_SKIP_EMBEDDER_PREWARM") == "1":
        return "disabled"

    cached = is_downloaded()

    if offline:
        # Offline means offline for this subsystem too. HF_HUB_OFFLINE is
        # what fastembed itself honors (it converts to local_files_only),
        # so it also covers the lazy path if anything embeds later without
        # coming through prepare().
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
