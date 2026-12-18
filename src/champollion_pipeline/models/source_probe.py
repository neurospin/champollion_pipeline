"""What --plan reports about the stage 4 models source: one Hugging Face metadata request, never a download.

probe_models_source gives the models object of the --plan output: the source, its type (huggingface, url or local),
whether the Hugging Face repository answered a metadata request (reachable) and whether the model set is there (found).
Only a Hugging Face source sends a request; no source writes a file or downloads a model file.
"""

import logging
import os

try:
    import huggingface_hub
except ImportError:
    huggingface_hub = None

import champollion_utils.logger  # noqa: F401 - installs Logger.trace/output/fail

from champollion_pipeline.models.fetch import HuggingFaceStrategy, RemoteArchiveStrategy, use_system_ca_bundle

logger = logging.getLogger(__name__)

MODELS_TYPE_HUGGINGFACE = "huggingface"
MODELS_TYPE_URL = "url"
MODELS_TYPE_LOCAL = "local"
PROBE_TIMEOUT_SECONDS = 10.0
PROBE_FAILED_TEXT = (
    "--plan: the Hugging Face metadata request on {repo_id} failed ({error}); the models entry holds reachable false "
    "and found null, and no model file was downloaded"
)


def classify_models_source(source: str) -> str:
    """huggingface for a repository id or huggingface.co URL (an existing local folder excluded), url for a remote
    archive URL, else local."""
    if HuggingFaceStrategy().can_handle(source) and not os.path.isdir(source):
        return MODELS_TYPE_HUGGINGFACE
    if RemoteArchiveStrategy().can_handle(source):
        return MODELS_TYPE_URL
    return MODELS_TYPE_LOCAL


def probe_models_source(source: str, masks: str, *, token: str | None = None) -> dict[str, object]:
    """The models object {source, type, reachable, found} of ``source`` for the Mask version ``masks``.

    Only a Hugging Face source sends a request (one model_info call); a failed request logs one WARNING and gives
    reachable false, found null. A local source is found when its path exists; a remote archive URL gives nulls.
    """
    assert len(masks) > 0, "models_source_probe.probe_models_source pre: len(masks) > 0"
    kind = classify_models_source(source)
    reachable: bool | None = None
    found: bool | None = None
    if kind == MODELS_TYPE_HUGGINGFACE:
        reachable, found = _probe_hugging_face(HuggingFaceStrategy()._extract_repo_id(source), masks, token)
    elif kind == MODELS_TYPE_LOCAL:
        found = os.path.exists(source)
    result: dict[str, object] = {"source": source, "type": kind, "reachable": reachable, "found": found}
    assert len(result) == 4, "models_source_probe.probe_models_source post: len(result) == 4"
    assert result["type"] == "huggingface" or result["reachable"] is None, (
        'models_source_probe.probe_models_source post: result["type"] == "huggingface" or result["reachable"] is None'
    )
    assert result["reachable"] is not False or result["found"] is None, (
        'models_source_probe.probe_models_source post: result["reachable"] is not False or result["found"] is None'
    )
    return result


def _probe_hugging_face(repo_id: str, masks: str, token: str | None) -> tuple[bool, bool | None]:
    """(reachable, found) from one metadata request on repo_id; (False, None) and one WARNING when it fails."""
    try:
        if huggingface_hub is None:
            raise ImportError("huggingface_hub is not installed")
        use_system_ca_bundle()
        info = huggingface_hub.model_info(repo_id, timeout=PROBE_TIMEOUT_SECONDS, token=token)
    except Exception as error:  # every failed request (offline, no network, 4xx, 5xx) is a warning, never an error
        logger.warning(PROBE_FAILED_TEXT.format(repo_id=repo_id, error=error))
        return False, None
    prefix = masks + "/"
    return True, any(sibling.rfilename.startswith(prefix) for sibling in info.siblings or [])
