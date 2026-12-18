"""Model set fetch strategies (local path, Hugging Face, remote archive, interactive fallback) and their order."""

import argparse
import logging
import os
import sys
import urllib.request
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from os.path import abspath, exists, join
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import huggingface_hub
except ImportError:
    huggingface_hub = None

import champollion_utils.logger  # noqa: F401 - installs Logger.trace/output/fail

from champollion_pipeline.models.cache import MODEL_SET_FILE_NAME, ModelSet, write_model_set
from champollion_pipeline.utils.archive import extract_archive, remove_stale_cache, reuse_cached_extraction

logger = logging.getLogger(__name__)

HF_FALLBACK_REPO_ID = "neurospin/Champollion_V1"
SYSTEM_CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"

# The one INFO record of a --auto download in place of the local copy prompt; {what} names the subfolder or the whole
# repository.
AUTO_DOWNLOAD_RECORD = (
    "Local copy picked by --auto: no (candidates: no, yes); models source not found: {source}; "
    "downloading {what} of the Hugging Face fallback repository {repo_id}"
)


def use_system_ca_bundle() -> None:
    """Point SSL_CERT_FILE at the system CA bundle when neither SSL_CERT_FILE nor REQUESTS_CA_BUNDLE is set.

    The env's certifi bundle can be incomplete (e.g. behind a corporate proxy with a custom root CA); the Hugging Face
    download and the --plan metadata request (models.source_probe) both apply this rule.
    """
    is_unset = not os.environ.get("SSL_CERT_FILE") and not os.environ.get("REQUESTS_CA_BUNDLE")
    if is_unset and os.path.exists(SYSTEM_CA_BUNDLE):
        os.environ["SSL_CERT_FILE"] = SYSTEM_CA_BUNDLE


class ModelFetchStrategy(ABC):
    """Abstract base class for model fetching strategies."""

    @abstractmethod
    def can_handle(self, models_path: str) -> bool:
        """Check if this strategy can handle the given path."""
        pass

    @abstractmethod
    def fetch(self, models_path: str, extract_to: str, no_cache: bool = False) -> str:
        """Fetch models and return the local path."""
        pass


class LocalPathStrategy(ModelFetchStrategy):
    """Strategy for handling local file paths."""

    def can_handle(self, models_path: str) -> bool:
        """Check if path exists locally."""
        return exists(models_path)

    def fetch(self, models_path: str, extract_to: str, no_cache: bool = False) -> str:
        """Return the local path as-is, or extract if it's an archive."""
        # If it's a directory, use it directly
        if os.path.isdir(models_path):
            logger.trace(f"Models found at local path: {models_path}")
            return models_path

        # If it's an archive file, check cache or extract
        if any(models_path.endswith(ext) for ext in [".tar.xz", ".tar.gz", ".tgz", ".gz"]):
            # Compute cache path based on archive name
            # Extract to a subdirectory named after the archive
            archive_name = Path(models_path).stem
            if archive_name.endswith(".tar"):
                archive_name = Path(archive_name).stem
            cached_path = join(extract_to, archive_name)

            if reuse_cached_extraction(cached_path, no_cache, require_content=True):
                logger.trace("Use --no-cache to force re-extraction")
                return cached_path

            logger.trace(f"Local archive found: {models_path}")
            logger.trace(f"Extracting to: {cached_path}")
            remove_stale_cache(cached_path, no_cache)
            return self._extract_archive(models_path, cached_path)

        # Otherwise, assume it's a regular file/directory and return as-is
        logger.trace(f"Models found at local path: {models_path}")
        return models_path

    def _extract_archive(self, archive_path: str, extract_to: str) -> str:
        """Extract archive into extract_to and return extract_to (or the decompressed .gz file)."""
        return extract_archive(archive_path, extract_to, top_level=False)


class HuggingFaceStrategy(ModelFetchStrategy):
    """Strategy for handling Hugging Face repository IDs and URLs."""

    def __init__(self, subfolder: str | None = None):
        self.subfolder = subfolder

    def can_handle(self, models_path: str) -> bool:
        """Check if path looks like a Hugging Face repo ID or URL."""
        # Check if it's a huggingface.co URL
        parsed = urlparse(models_path)
        if parsed.scheme in ["http", "https"]:
            return "huggingface.co" in parsed.netloc
        # HF repo IDs are typically in format: username/repo-name
        # Check if it looks like a repo ID (no file extensions)
        return (
            "/" in models_path
            and not models_path.startswith("/")
            and not any(models_path.endswith(ext) for ext in [".tar.xz", ".tar.gz", ".tgz", ".gz", ".zip"])
        )

    def _extract_repo_id(self, models_path: str) -> str:
        """Extract repo ID from a Hugging Face URL or return as-is if already a repo ID."""
        parsed = urlparse(models_path)
        if parsed.scheme in ["http", "https"] and "huggingface.co" in parsed.netloc:
            # URL format: https://huggingface.co/username/repo-name
            # Path is /username/repo-name, strip leading slash
            path_parts = parsed.path.strip("/").split("/")
            if len(path_parts) >= 2:
                return "/".join(path_parts[:2])  # username/repo-name
            elif len(path_parts) == 1:
                return path_parts[0]  # Just repo-name for official repos
        return models_path  # Already a repo ID

    def fetch(self, models_path: str, extract_to: str, no_cache: bool = False) -> str:
        """Download from Hugging Face."""
        try:
            # Extract repo ID from URL if needed
            repo_id = self._extract_repo_id(models_path)
            logger.trace(f"Attempting to download from Hugging Face: {repo_id}")
            if self.subfolder:
                logger.trace(f"Model version subfolder: {self.subfolder}")
            if huggingface_hub is None:
                raise ImportError("huggingface_hub not installed")

            use_system_ca_bundle()

            # Cache per (repo, subfolder) to avoid collisions across model versions
            repo_name = repo_id.split("/")[-1]
            cache_name = f"{repo_name}_{self.subfolder}" if self.subfolder else repo_name
            local_path = join(extract_to, cache_name)

            # HuggingFace handles caching internally, but we can force redownload
            # snapshot_download does not accept subfolder; use allow_patterns instead
            allow_patterns = [f"{self.subfolder}/*"] if self.subfolder else None
            downloaded_path = huggingface_hub.snapshot_download(
                repo_id=repo_id, local_dir=local_path, allow_patterns=allow_patterns, force_download=no_cache
            )
            if self.subfolder:
                downloaded_path = join(downloaded_path, self.subfolder)

        except ImportError as e:
            raise ImportError(
                "huggingface_hub is required for Hugging Face downloads. Install it with: pip install huggingface_hub"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to download from Hugging Face: {e}") from e
        if self.subfolder:
            self._ensure_model_set_marker(downloaded_path)
        logger.output(f"Successfully downloaded from Hugging Face to: {downloaded_path}")
        return downloaded_path

    def _ensure_model_set_marker(self, model_set_dir: str) -> None:
        """Write model_set.json (model_version and masks = the subfolder) unless one is already there; a write
        failure only warns."""
        path = join(model_set_dir, MODEL_SET_FILE_NAME)
        if os.path.lexists(path):
            return
        try:
            write_model_set(model_set_dir, ModelSet(self.subfolder, self.subfolder))
        except OSError as err:
            warnings.warn(
                f"Could not write {path} ({err}); the model set is used without a model_set.json marker",
                UserWarning,
                stacklevel=2,
            )
            return
        logger.output(f"Model set marker written: {path}")


class RemoteArchiveStrategy(ModelFetchStrategy):
    """Strategy for handling remote archive URLs."""

    def can_handle(self, models_path: str) -> bool:
        """Check if path is a remote URL to an archive."""
        parsed = urlparse(models_path)
        if parsed.scheme not in ["http", "https", "ftp"]:
            return False
        # Check if it ends with archive extensions
        return any(models_path.endswith(ext) for ext in [".tar.xz", ".tar.gz", ".tgz", ".gz", ".zip"])

    def fetch(self, models_path: str, extract_to: str, no_cache: bool = False) -> str:
        """Download and extract remote archive."""
        # Compute cache path based on archive name
        filename = Path(urlparse(models_path).path).name
        archive_name = Path(filename).stem
        if archive_name.endswith(".tar"):
            archive_name = Path(archive_name).stem
        cached_path = join(extract_to, archive_name)

        if reuse_cached_extraction(cached_path, no_cache):
            logger.trace("Use --no-cache to force re-download")
            return cached_path
        remove_stale_cache(cached_path, no_cache)

        logger.trace(f"Downloading archive from: {models_path}")

        # Download to temporary file
        local_archive = join(extract_to, filename)

        try:
            urllib.request.urlretrieve(models_path, local_archive)
            logger.trace(f"Downloaded to: {local_archive}")

            # Extract the archive
            extracted_path = self._extract_archive(local_archive, extract_to)

            # Clean up the archive file
            os.remove(local_archive)

            return extracted_path

        except Exception as e:
            raise RuntimeError(f"Failed to download or extract archive: {e}") from e

    def _extract_archive(self, archive_path: str, extract_to: str) -> str:
        """Extract archive and return path to its top-level entry."""
        logger.trace(f"Extracting {archive_path}...")
        return extract_archive(archive_path, extract_to, top_level=True)


class InteractiveFallbackStrategy(ModelFetchStrategy):
    """Fallback strategy that asks user for local archive."""

    def can_handle(self, models_path: str) -> bool:
        """This strategy handles all cases as a fallback."""
        return True

    def fetch(self, models_path: str, extract_to: str, no_cache: bool = False) -> str:
        """Ask user for local archive path (only works in interactive mode)."""
        logger.warning(f"Cannot automatically retrieve models from: {models_path}")

        # Check if we're in an interactive terminal
        if not sys.stdin.isatty():
            raise RuntimeError(
                f"Cannot find models at: {models_path}\n"
                f"When running non-interactively, please provide:\n"
                f"  - A valid local path to the models directory\n"
                f"  - A local archive file (.tar.xz, .tar.gz)\n"
                f"  - A HuggingFace repo ID (e.g., 'neurospin/Champollion_V1')"
            )

        logger.trace("Please provide a local path to the models or archive.")
        response = input("Do you have a local copy? (yes/no): ").strip()

        if response.lower() not in ["yes", "y"]:
            logger.warning("Cannot proceed without models. Exiting gracefully.")
            sys.exit(0)

        archive_path = input("Path to models directory or archive (tar.xz, tar.gz, .gz): ").strip()

        if not exists(archive_path):
            raise FileNotFoundError(f"Path not found: {archive_path}")

        # If it's a directory, use it directly
        if os.path.isdir(archive_path):
            logger.trace(f"Using models from directory: {archive_path}")
            return archive_path

        # Check for cached extraction
        archive_name = Path(archive_path).stem
        if archive_name.endswith(".tar"):
            archive_name = Path(archive_name).stem
        cached_path = join(extract_to, archive_name)

        if reuse_cached_extraction(cached_path, no_cache):
            logger.trace("Use --no-cache to force re-extraction")
            return cached_path
        remove_stale_cache(cached_path, no_cache)

        logger.trace(f"Extracting archive: {archive_path}")
        return self._extract_archive(archive_path, extract_to)

    def _extract_archive(self, archive_path: str, extract_to: str) -> str:
        """Extract archive and return path to its top-level entry."""
        return extract_archive(archive_path, extract_to, top_level=True)


class AutoDownloadFallbackStrategy(ModelFetchStrategy):
    """Fallback strategy of --auto: download from the Hugging Face fallback repository, with no prompt."""

    def __init__(self, model_version: str | None) -> None:
        self.model_version = model_version

    def can_handle(self, models_path: str) -> bool:
        """This strategy handles all cases as a fallback."""
        return True

    def fetch(self, models_path: str, extract_to: str, no_cache: bool = False) -> str:
        """Log one INFO record, then download HF_FALLBACK_REPO_ID (the model_version subfolder, else all of it)."""
        what = f"the {self.model_version} subfolder" if self.model_version else "the whole repository"
        logger.info(AUTO_DOWNLOAD_RECORD.format(source=models_path, what=what, repo_id=HF_FALLBACK_REPO_ID))
        return HuggingFaceStrategy(subfolder=self.model_version).fetch(HF_FALLBACK_REPO_ID, extract_to, no_cache)


def _cascade_entry(models_cache: str, masks: str) -> str:
    """The folder HuggingFaceStrategy leaves for the model set masks: <models_cache>/Champollion_V1_<masks>/<masks>."""
    repo_name = HF_FALLBACK_REPO_ID.split("/")[-1]
    return join(models_cache, f"{repo_name}_{masks}", masks)


def resolve_models_source(models_path: str, root_path: str, models_cache: str, masks: str) -> str:
    """Return the stage 4 models source by the fallback cascade (TASK-MODELSRC-BDRABCZUK-EFFEE1006BFE).

    Args:
        models_path: explicit --models-path or config models_path; "" when not set.
        root_path: the checkout root, whose models folder is the default local model set.
        models_cache: the resolved models cache root of the dataset.
        masks: the --masks model set name.

    Returns:
        models_path unchanged when non-empty (no existence check); else the first existing folder of
        <root_path>/models and <models_cache>/Champollion_V1_<masks>/<masks>; else HF_FALLBACK_REPO_ID.

    Complexity: O(1), at most two directory checks; no write, no network, no environment access.
    """
    local = [
        ("default models folder", join(root_path, "models")),
        ("models cache", _cascade_entry(models_cache, masks)),
    ]
    if models_path:
        step, result = "--models-path", models_path
    else:
        step, result = next(
            ((label, path) for label, path in local if os.path.isdir(path)),
            ("Hugging Face fallback", HF_FALLBACK_REPO_ID),
        )
    assert models_path == "" or result == models_path, (
        'models_source_cascade.resolve_models_source post: models_path == "" or result == models_path'
    )
    assert len(result) > 0, "models_source_cascade.resolve_models_source post: len(result) > 0"
    logger.output(f"Stage 4 models source ({step}): {result}")
    return result


def fetch_model_set(
    models_path: str, extract_to: str, model_version: str | None, no_cache: bool, *, auto: bool = False
) -> tuple[str, dict]:
    """Fetch the model set with the first strategy that succeeds and return (local path, models source).

    Hugging Face and remote archive URLs are tried first on the original path (path resolution would destroy their
    patterns), then a local path or archive, then the fallback: the interactive one, or with auto (stage 4 --auto) a
    download from the Hugging Face fallback repository with no prompt.
    """
    hf_strategy = HuggingFaceStrategy(subfolder=model_version)
    if hf_strategy.can_handle(models_path):
        try:
            fetched = hf_strategy.fetch(models_path, extract_to, no_cache)
            return fetched, {
                "type": "huggingface",
                "repo_id": hf_strategy._extract_repo_id(models_path),
                "subfolder": model_version,
            }
        except Exception as e:
            logger.warning(f"HuggingFace strategy failed: {e}", exc_info=True)
            # Continue to other strategies

    remote_strategy = RemoteArchiveStrategy()
    if remote_strategy.can_handle(models_path):
        try:
            fetched = remote_strategy.fetch(models_path, extract_to, no_cache)
            return fetched, {"type": "url", "url": models_path}
        except Exception as e:
            logger.warning(f"Remote archive strategy failed: {e}", exc_info=True)
            # Continue to other strategies

    # Resolve relative paths to absolute for local file strategies
    # This ensures relative paths like ../../models.tar.xz work
    resolved_path = models_path
    if not urlparse(models_path).scheme and not models_path.startswith("/"):  # Relative local path
        resolved_path = abspath(models_path)

    # Try local path strategy with resolved path
    local_strategy = LocalPathStrategy()
    if local_strategy.can_handle(resolved_path):
        try:
            fetched = local_strategy.fetch(resolved_path, extract_to, no_cache)
            return fetched, {"type": "local", "path": os.path.abspath(resolved_path)}
        except Exception as e:
            logger.warning(f"Local path strategy failed: {e}", exc_info=True)
            # Continue to fallback

    if auto:
        fetched = AutoDownloadFallbackStrategy(model_version).fetch(resolved_path, extract_to, no_cache)
        return fetched, {"type": "huggingface", "repo_id": HF_FALLBACK_REPO_ID, "subfolder": model_version}

    # Fallback: ask user interactively
    fallback_strategy = InteractiveFallbackStrategy()
    fetched = fallback_strategy.fetch(resolved_path, extract_to, no_cache)
    return fetched, {"type": "local", "path": os.path.abspath(fetched)}


def fetch_model_set_for_args(
    models_path: str,
    extract_to: str,
    args: argparse.Namespace,
    fetch: Callable[..., tuple[str, dict]] = fetch_model_set,
) -> tuple[str, dict]:
    """``fetch`` (fetch_model_set) with the --model-version, --no-cache and --auto values of the stage 4 ``args``."""
    return fetch(
        models_path,
        extract_to,
        getattr(args, "model_version", None),
        getattr(args, "no_cache", False),
        auto=getattr(args, "auto", False),
    )


@contextmanager
def recording_fetch_failure(holder: Any) -> Iterator[None]:
    """Set ``holder.models_fetch_failed``: True when the block raises an Exception (re-raised), else False.

    KeyboardInterrupt and SystemExit are not Exceptions: they propagate and leave it False.
    """
    holder.models_fetch_failed = False
    try:
        yield
    except Exception:
        holder.models_fetch_failed = True
        raise
