"""champollion-pipeline --plan: the models entry, from a Hugging Face metadata request, with no model download.

TASK-PLANHF-BDRABCZUK-E7D81D602308 (epic TASK-REL101-BDRABCZUK-D127D1ABB5CE, release 1.0.1), Feedback
FB-FB1DOT1-BDRABCZUK-8394DB719F2E item 4. USER DECISIONS 2026-12-17: --plan checks with a metadata request only that
the Hugging Face model repository is reachable and holds the <masks>/ folder, never downloads; an offline or unreachable
repository gives a WARNING, not an error; the plan gains the additive optional key models, schema_version stays 1; a
local models source reports its presence instead.

- REQ-PLANHF-BDRABCZUK-5B964E976305 (stakeholder): --plan states whether the stage 4 model set is found, no download.
- REQ-PLANHF-BDRABCZUK-88E5513223CF: models null when generate_embeddings is not among the stages.
- REQ-PLANHF-BDRABCZUK-8E02E4EDF2DE: models.source is the stage 4 models source of the same command without --plan.
- REQ-PLANHF-BDRABCZUK-C270E54DFBD5, -BD71FF31E0FB, -15B12AE725C7: models.type huggingface, url, local.
- REQ-PLANHF-BDRABCZUK-3E4305FAA6F8: Hugging Face source: models.reachable true when the metadata request succeeds,
  else false.
- REQ-PLANHF-BDRABCZUK-97534F05688F: request succeeded: models.found tells whether a file lies below <masks>/.
- REQ-PLANHF-BDRABCZUK-230C8DAD8C19: request failed: models.found null.
- REQ-PLANHF-BDRABCZUK-D0A5F2E00A1A: request failed: one WARNING record naming the repository.
- REQ-PLANHF-BDRABCZUK-082FD29365BE: local source: models.found tells whether the source exists.
- REQ-PLANHF-BDRABCZUK-E1EDF8BC723E: source other than Hugging Face: models.reachable null.
- REQ-PLANHF-BDRABCZUK-406C3F85EE03: remote archive URL: models.found null.
- REQ-PLANHF-BDRABCZUK-3BC5F49A20A3: source other than Hugging Face: no Hugging Face request.
- REQ-PLANHF-BDRABCZUK-0DD8511A37EB, -BD013228A826: no model file downloaded, sequential and streaming mode.
- REQ-PLANHF-BDRABCZUK-AD7CB6681A0C, -E6CDAAF4D3BB: the --plan help entry and the docs/usage.md --plan row name it.
- REQ-PLANHF-BDRABCZUK-E6854136DE32 (USER DECISION 2026-12-17 18:20): streaming --plan logs one OUTPUT record naming
  reachable with the value sequential --plan holds; the WARNING record (-D0A5F2E00A1A) is tested in streaming mode too.

Seam: the tests replace huggingface_hub by a fake hub through attribute access on the module (huggingface_hub.HfApi
and the module-level model_info, list_repo_files, list_repo_tree, file_exists and repo_exists functions), the way
models/fetch.py reaches huggingface_hub.snapshot_download at call time; the download functions (snapshot_download,
hf_hub_download) only record their calls. A socket guard records and refuses every network connection, and each test
fails when one was attempted: no test reaches the network. Oracles: the models sources are the --models-path values
given here; the repository file lists are written here by hand.

Harness: tests/main_input_autodetect_harness.py (fake standard streams, temporary working directory). This file is
deliberately not a tests/test_docs_*.py file: ``verify_ignore`` skips those.
"""

import json
import re
import socket
from pathlib import Path
from types import SimpleNamespace

import httpx
import huggingface_hub
import pytest
from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled, RemoteEntryNotFoundError

from champollion_pipeline import cli
from champollion_pipeline.derivatives_layout import DEFAULT_MASKS_VERSION
from champollion_pipeline.models.cache import ModelSet, write_model_set
from tests.main_input_autodetect_harness import (
    STAGE1,
    STAGE2,
    _batch,
    _config,
    _exit_status,
    _main_module_under_test,
    _t1_dataset,
)
from tests.test_main_plan_mode import no_stage_run  # noqa: F401, V103 - usefixtures
from tests.test_main_plan_streaming import (  # noqa: V104 - dry_runner: fixture used by pytest.mark.usefixtures
    _naming,
    _output_messages,
    _streaming_config,
    dry_runner,  # noqa: F401
)

pytestmark = pytest.mark.unit  # noqa: V107

ROOT = Path(__file__).resolve().parents[1]
PLAN_OPTION = "--plan"
STAGE4 = "generate_embeddings"
HF_REPO = "neurospin/Champollion_V1"
HF_URL = f"https://huggingface.co/{HF_REPO}"
ARCHIVE_URL = "https://example.org/champollion_models.tar.gz"
HUB_URL = f"https://huggingface.co/api/models/{HF_REPO}"
REPO_WITH_MASKS = (
    "README.md",
    f"{DEFAULT_MASKS_VERSION}/model_set.json",
    f"{DEFAULT_MASKS_VERSION}/SC-sylv_left/name_model/.hydra/config.yaml",
)
REPO_WITHOUT_MASKS = ("README.md", "canonical_25/model_set.json", f"{DEFAULT_MASKS_VERSION}_old/model_set.json")
METADATA_CALLS = ("model_info", "list_repo_files", "list_repo_tree", "file_exists", "repo_exists")
DOWNLOAD_CALLS = ("snapshot_download", "hf_hub_download")
PLAN_ROW = re.compile(r"^\|\s*`--plan`\s*\|.*$", re.MULTILINE)
MODELS_WORD = re.compile(r"\bmodels\b", re.IGNORECASE)
REACHABLE_WORD = re.compile(r"\breachable\b")
# The key reachable then its JSON value: "reachable": true (json.dumps), reachable: true or reachable=true.
REACHABLE_VALUE = re.compile(r"\breachable\b\W*(true|false|null)\b")
WARNING = 30
# The Sulcal region every run here processes, and its two region model names (one per hemisphere).
PROCESSED_REGION = "S.C.-sylv."
REGION_MODELS = ("SC-sylv_left", "SC-sylv_right")


def _http_error(cls: type[HfHubHTTPError], status: int, message: str) -> HfHubHTTPError:
    """A huggingface_hub HTTP error of class ``cls`` carrying a response of ``status``."""
    return cls(message, response=httpx.Response(status, request=httpx.Request("GET", HUB_URL)))


# Each way a metadata request fails on an offline machine or an unreachable hub.
REQUEST_FAILURES = {
    "offline_mode": lambda: OfflineModeIsEnabled("Cannot reach the Hub: offline mode is enabled (HF_HUB_OFFLINE=1)"),
    "no_network": lambda: httpx.ConnectError("[Errno 101] Network is unreachable"),
    "hub_unavailable": lambda: _http_error(HfHubHTTPError, 503, "503 Server Error: Service Unavailable"),
}


# ====================== Fake hub and network guard ======================


class _FakeHub:
    """huggingface_hub for a probe: metadata answers from ``files`` (or ``error`` raised), downloads recorded."""

    def __init__(self, files: tuple[str, ...] = (), error: BaseException | None = None) -> None:
        self.files = list(files)
        self.error = error
        self.requests: list[tuple[str, str]] = []
        self.downloads: list[tuple[str, tuple, dict]] = []

    def _request(self, name: str, repo_id: str) -> None:
        self.requests.append((name, repo_id))
        if self.error is not None:
            raise self.error

    def model_info(self, repo_id, *_args, **_kwargs):  # noqa: V105 - set on huggingface_hub by _install_hub
        self._request("model_info", repo_id)
        return SimpleNamespace(id=repo_id, siblings=[SimpleNamespace(rfilename=name) for name in self.files])

    def list_repo_files(self, repo_id, *_args, **_kwargs) -> list[str]:  # noqa: V105 - set on huggingface_hub by _install_hub
        self._request("list_repo_files", repo_id)
        return list(self.files)

    def list_repo_tree(self, repo_id, path_in_repo=None, *_args, recursive=False, **_kwargs):  # noqa: V105 - set on huggingface_hub by _install_hub
        self._request("list_repo_tree", repo_id)
        prefix = f"{path_in_repo.strip('/')}/" if path_in_repo else ""
        below = [name for name in self.files if name.startswith(prefix)]
        if prefix and not below:
            raise _http_error(RemoteEntryNotFoundError, 404, f"404 Client Error: entry {path_in_repo} not found")
        if recursive:
            return [SimpleNamespace(path=name) for name in below]
        children = {prefix + name[len(prefix) :].split("/")[0] for name in below}
        return [SimpleNamespace(path=name) for name in sorted(children)]

    def file_exists(self, repo_id, filename, *_args, **_kwargs) -> bool:  # noqa: V105 - set on huggingface_hub by _install_hub
        self._request("file_exists", repo_id)
        return filename in self.files

    def repo_exists(self, repo_id, *_args, **_kwargs) -> bool:  # noqa: V105 - set on huggingface_hub by _install_hub
        self._request("repo_exists", repo_id)
        return True

    def snapshot_download(self, *args, **kwargs) -> str:
        self.downloads.append(("snapshot_download", args, kwargs))
        return "/synthetic/snapshot"

    def hf_hub_download(self, *args, **kwargs) -> str:  # noqa: V105 - set on huggingface_hub by _install_hub
        self.downloads.append(("hf_hub_download", args, kwargs))
        return "/synthetic/file"


def _install_hub(monkeypatch, hub: _FakeHub) -> _FakeHub:
    """Put ``hub`` behind huggingface_hub.HfApi and the module-level metadata and download functions."""

    class _FakeHfApi:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def __getattr__(self, name: str):
            return getattr(hub, name)

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    for name in (*METADATA_CALLS, *DOWNLOAD_CALLS):
        monkeypatch.setattr(huggingface_hub, name, getattr(hub, name))
    return hub


@pytest.fixture(autouse=True)  # noqa: V103
def no_network(monkeypatch):
    """Every socket connection is refused and recorded; the test fails afterwards when one was attempted."""
    attempts: list[tuple] = []

    def _refuse(*args, **_kwargs):
        attempts.append(args[1:] if args and isinstance(args[0], socket.socket) else args)
        raise OSError("network access refused under test")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    yield attempts
    assert attempts == [], f"network connections attempted: {attempts}"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


# ====================== Running main() ======================


def _plan(main_module, monkeypatch, config, *args: str) -> dict:
    """The --plan JSON object of main() on ``config`` with ``args``; fails unless the exit status is 0."""
    terminal = _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION, *args)
    stdout = terminal.stdout.getvalue()
    assert status == 0, f"--plan exit status {status}, expected 0; standard output: {stdout!r}"
    plan = json.loads(stdout)
    assert isinstance(plan, dict), f"--plan printed {type(plan).__name__}, not one JSON object"
    return plan


def _source_config(main_module, tmp_path: Path, models_source: str):
    """A config-less T1 run (stages 1 to 6) of the one Sulcal region PROCESSED_REGION whose --models-path is
    ``models_source``."""
    config = _config(main_module, tmp_path, _t1_dataset(tmp_path))
    config.models_path = models_source  # noqa: V101
    config.dataset.regions = [PROCESSED_REGION]  # noqa: V101
    return config


def _models(plan: dict) -> dict:
    """The models object of ``plan``; fails when the key is missing or holds no object."""
    assert "models" in plan, f"the --plan output holds no models key: {sorted(plan)}"
    models = plan["models"]
    assert isinstance(models, dict), f"models holds {models!r}, not an object"
    return models


def _local_folder(tmp_path: Path) -> str:
    """An existing local model set folder holding the PROCESSED_REGION models, its model_set.json naming the default
    Mask version (the local model set check of the run passes on it)."""
    folder = tmp_path / "local_models"
    for region_model in REGION_MODELS:
        (folder / region_model / "logs").mkdir(parents=True)
    write_model_set(str(folder), ModelSet(DEFAULT_MASKS_VERSION, DEFAULT_MASKS_VERSION))
    return str(folder)


def _local_archive(tmp_path: Path) -> str:
    archive = tmp_path / "local_models.tar.gz"
    archive.write_bytes(b"synthetic archive")
    return str(archive)


def _local_missing(tmp_path: Path) -> str:
    return str(tmp_path / "absent_models")


LOCAL_SOURCES = {"folder": (_local_folder, True), "archive": (_local_archive, True), "missing": (_local_missing, False)}


# ====================== models key and source ======================


@pytest.mark.usefixtures("no_stage_run")
def test_plan_models_null_without_generate_embeddings(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-88E5513223CF: stages 1 and 2 only: the models key holds null, and no request is sent."""
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO), "--stages", STAGE1, STAGE2)
    assert STAGE4 not in plan["stages"], plan["stages"]
    assert "models" in plan and plan["models"] is None, plan
    assert hub.requests == [], f"Hugging Face requests for a run without {STAGE4}: {hub.requests}"


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("source", ["local", "huggingface", "url"])
def test_plan_models_source_is_the_stage4_models_source(main_module, monkeypatch, tmp_path, source):
    """REQ-PLANHF-BDRABCZUK-8E02E4EDF2DE: a --models-path value is the stage 4 models source as given."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    models_source = {"local": _local_missing(tmp_path), "huggingface": HF_REPO, "url": ARCHIVE_URL}[source]
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, models_source))
    assert _models(plan).get("source") == models_source, plan["models"]


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("models_source", [HF_REPO, HF_URL], ids=["repo_id", "hub_url"])
def test_plan_models_type_huggingface_for_a_hf_repository(main_module, monkeypatch, tmp_path, models_source):
    """REQ-PLANHF-BDRABCZUK-C270E54DFBD5: a repository id or a huggingface.co URL: type huggingface."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, models_source))
    assert _models(plan).get("type") == "huggingface", plan["models"]


@pytest.mark.usefixtures("no_stage_run")
def test_plan_models_type_url_for_a_remote_archive_url(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-BD71FF31E0FB: a remote .tar.gz URL: type url."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, ARCHIVE_URL))
    assert _models(plan).get("type") == "url", plan["models"]


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("local", sorted(LOCAL_SOURCES))
def test_plan_models_type_local_for_a_local_source(main_module, monkeypatch, tmp_path, local):
    """REQ-PLANHF-BDRABCZUK-15B12AE725C7: a local folder, a local archive, a missing local path: type local."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    make, _exists = LOCAL_SOURCES[local]
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, make(tmp_path)))
    assert _models(plan).get("type") == "local", plan["models"]


# ====================== Hugging Face source ======================


@pytest.mark.usefixtures("no_stage_run")
def test_plan_models_reachable_true_when_the_hf_metadata_request_succeeds(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-3E4305FAA6F8: the metadata request answers: reachable true, a request was sent."""
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO))
    assert _models(plan).get("reachable") is True, plan["models"]
    assert [repo for _name, repo in hub.requests] and {repo for _name, repo in hub.requests} == {HF_REPO}, hub.requests


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("failure", sorted(REQUEST_FAILURES))
def test_plan_models_reachable_false_when_the_hf_metadata_request_fails(main_module, monkeypatch, tmp_path, failure):
    """REQ-PLANHF-BDRABCZUK-3E4305FAA6F8: offline mode, no network, hub unavailable: reachable false, exit status 0."""
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS, REQUEST_FAILURES[failure]()))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO))
    assert _models(plan).get("reachable") is False, plan["models"]
    assert hub.requests, "no Hugging Face metadata request was sent"


@pytest.mark.usefixtures("no_stage_run")
def test_plan_models_found_true_when_the_hf_repository_holds_the_masks_folder(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-97534F05688F, REQ-PLANHF-BDRABCZUK-5B964E976305: files lie below <masks>/: found true, and
    nothing was downloaded."""
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO))
    assert _models(plan).get("found") is True, plan["models"]
    assert hub.downloads == [], f"model files downloaded under --plan: {hub.downloads}"


@pytest.mark.usefixtures("no_stage_run")
def test_plan_models_found_false_when_the_hf_repository_lacks_the_masks_folder(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-97534F05688F: no file below <masks>/ (a folder whose name only starts with it does not
    count): found false, reachable true."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITHOUT_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO))
    models = _models(plan)
    assert models.get("found") is False, models
    assert models.get("reachable") is True, models


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("failure", sorted(REQUEST_FAILURES))
def test_plan_models_found_null_when_the_hf_metadata_request_fails(main_module, monkeypatch, tmp_path, failure):
    """REQ-PLANHF-BDRABCZUK-230C8DAD8C19: the metadata request fails: found null."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS, REQUEST_FAILURES[failure]()))
    models = _models(_plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO)))
    assert "found" in models and models["found"] is None, models


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("failure", sorted(REQUEST_FAILURES))
def test_plan_logs_one_warning_naming_the_unreachable_hf_repository(
    main_module, monkeypatch, tmp_path, pipeline_caplog, failure
):
    """REQ-PLANHF-BDRABCZUK-D0A5F2E00A1A: the metadata request fails: one WARNING record names the repository, and the
    plan is still printed with exit status 0 (a warning, not an error)."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS, REQUEST_FAILURES[failure]()))
    _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO))
    naming = [
        record.getMessage()
        for record in pipeline_caplog.records
        if record.levelno == WARNING and HF_REPO in record.getMessage()
    ]
    assert len(naming) == 1, f"{len(naming)} WARNING records name {HF_REPO}: {naming}"


# ====================== Local and remote archive sources ======================


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("local", sorted(LOCAL_SOURCES))
def test_plan_models_found_tells_whether_the_local_source_exists(main_module, monkeypatch, tmp_path, local):
    """REQ-PLANHF-BDRABCZUK-082FD29365BE: an existing folder or archive: found true; a missing path: found false."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    make, exists = LOCAL_SOURCES[local]
    models = _models(_plan(main_module, monkeypatch, _source_config(main_module, tmp_path, make(tmp_path))))
    assert models.get("found") is exists, models


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("source", ["local", "url"])
def test_plan_models_reachable_null_for_a_source_other_than_hf(main_module, monkeypatch, tmp_path, source):
    """REQ-PLANHF-BDRABCZUK-E1EDF8BC723E: a local path or a remote archive URL: reachable null."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    models_source = _local_folder(tmp_path) if source == "local" else ARCHIVE_URL
    models = _models(_plan(main_module, monkeypatch, _source_config(main_module, tmp_path, models_source)))
    assert "reachable" in models and models["reachable"] is None, models


@pytest.mark.usefixtures("no_stage_run")
def test_plan_models_found_null_for_a_remote_archive_url(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-406C3F85EE03: a remote archive URL: found null."""
    _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    models = _models(_plan(main_module, monkeypatch, _source_config(main_module, tmp_path, ARCHIVE_URL)))
    assert "found" in models and models["found"] is None, models


@pytest.mark.usefixtures("no_stage_run")
@pytest.mark.parametrize("source", ["local", "url"])
def test_plan_sends_no_hf_request_for_a_source_other_than_hf(main_module, monkeypatch, tmp_path, source):
    """REQ-PLANHF-BDRABCZUK-3BC5F49A20A3: a local folder or a remote archive URL: no Hugging Face request, and the plan
    of a run with stage 4 was printed."""
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    models_source = _local_folder(tmp_path) if source == "local" else ARCHIVE_URL
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, models_source))
    assert STAGE4 in plan["stages"], plan["stages"]
    assert hub.requests == [], f"Hugging Face requests for the source {models_source}: {hub.requests}"


# ====================== No download ======================


@pytest.mark.usefixtures("no_stage_run")
def test_plan_downloads_no_model_file_in_sequential_mode(main_module, monkeypatch, tmp_path):
    """REQ-PLANHF-BDRABCZUK-0DD8511A37EB, REQ-PLANHF-BDRABCZUK-5B964E976305: a reachable Hugging Face source holding the
    masks folder: snapshot_download and hf_hub_download are never called; the plan of a run with stage 4 was printed."""
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    plan = _plan(main_module, monkeypatch, _source_config(main_module, tmp_path, HF_REPO))
    assert STAGE4 in plan["stages"], plan["stages"]
    assert hub.downloads == [], f"model files downloaded under --plan: {hub.downloads}"


@pytest.mark.usefixtures("dry_runner")
def test_plan_downloads_no_model_file_in_streaming_mode(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """REQ-PLANHF-BDRABCZUK-BD013228A826: streaming --plan on a reachable Hugging Face source: snapshot_download and
    hf_hub_download are never called; the scan listing ran (an OUTPUT record names the scan)."""

    def _refuse(*_args, **_kwargs):
        raise AssertionError("the sequential pipeline ran in streaming mode")

    monkeypatch.setattr(main_module.PipelineOrchestrator, "run", _refuse)
    hub = _install_hub(monkeypatch, _FakeHub(REPO_WITH_MASKS))
    config = _streaming_config(main_module, tmp_path, {"aa01": ("3TV0",)})
    config.models_path = HF_REPO  # noqa: V101
    _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION)
    listed = _naming(_output_messages(pipeline_caplog), "aa01")
    assert listed, f"no scan listed under --plan in streaming mode (exit status {status})"
    assert hub.downloads == [], f"model files downloaded under --plan in streaming mode: {hub.downloads}"


# ====================== Streaming mode: reachability ======================


def _streaming_plan_records(main_module, monkeypatch, tmp_path, pipeline_caplog, hub: _FakeHub) -> list[str]:
    """The OUTPUT messages of streaming --plan on the Hugging Face source HF_REPO behind ``hub``; fails unless a scan
    was listed and no model file was downloaded."""

    def _refuse(*_args, **_kwargs):
        raise AssertionError("the sequential pipeline ran in streaming mode")

    monkeypatch.setattr(main_module.PipelineOrchestrator, "run", _refuse)
    _install_hub(monkeypatch, hub)
    config = _streaming_config(main_module, tmp_path, {"aa01": ("3TV0",)})
    config.models_path = HF_REPO  # noqa: V101
    _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION)
    messages = _output_messages(pipeline_caplog)
    assert _naming(messages, "aa01"), f"no scan listed under --plan in streaming mode (exit status {status})"
    assert hub.downloads == [], f"model files downloaded under --plan in streaming mode: {hub.downloads}"
    return messages


def _logged_reachable(messages: list[str]) -> str:
    """The JSON value (true, false or null) of the one OUTPUT record naming the key reachable."""
    naming = [message for message in messages if REACHABLE_WORD.search(message)]
    assert len(naming) == 1, f"{len(naming)} OUTPUT records name the key reachable under streaming --plan: {naming}"
    value = REACHABLE_VALUE.search(naming[0])
    assert value, f"the OUTPUT record names the key reachable with no true, false or null value: {naming[0]!r}"
    return value.group(1)


@pytest.mark.usefixtures("dry_runner")
def test_plan_in_streaming_mode_logs_reachable_true_when_the_hf_metadata_request_succeeds(
    main_module, monkeypatch, tmp_path, pipeline_caplog
):
    """REQ-PLANHF-BDRABCZUK-E6854136DE32 (USER DECISION 2026-12-17 18:20): the metadata request answers: one OUTPUT
    record names reachable with true, the value sequential --plan holds (test_plan_models_reachable_true_...), and a
    metadata request on the repository was sent."""
    hub = _FakeHub(REPO_WITH_MASKS)
    messages = _streaming_plan_records(main_module, monkeypatch, tmp_path, pipeline_caplog, hub)
    assert _logged_reachable(messages) == "true", messages
    assert {repo for _name, repo in hub.requests} == {HF_REPO}, hub.requests


@pytest.mark.usefixtures("dry_runner")
@pytest.mark.parametrize("failure", sorted(REQUEST_FAILURES))
def test_plan_in_streaming_mode_logs_reachable_false_when_the_hf_metadata_request_fails(
    main_module, monkeypatch, tmp_path, pipeline_caplog, failure
):
    """REQ-PLANHF-BDRABCZUK-E6854136DE32 (USER DECISION 2026-12-17 18:20): offline mode, no network, hub unavailable:
    one OUTPUT record names reachable with false, the value sequential --plan holds."""
    hub = _FakeHub(REPO_WITH_MASKS, REQUEST_FAILURES[failure]())
    messages = _streaming_plan_records(main_module, monkeypatch, tmp_path, pipeline_caplog, hub)
    assert _logged_reachable(messages) == "false", messages
    assert hub.requests, "no Hugging Face metadata request was sent under streaming --plan"


@pytest.mark.usefixtures("dry_runner")
@pytest.mark.parametrize("failure", sorted(REQUEST_FAILURES))
def test_plan_in_streaming_mode_logs_one_warning_naming_the_unreachable_hf_repository(
    main_module, monkeypatch, tmp_path, pipeline_caplog, failure
):
    """REQ-PLANHF-BDRABCZUK-D0A5F2E00A1A in streaming mode (same report text as sequential --plan): the metadata
    request fails: one WARNING record names the repository."""
    hub = _FakeHub(REPO_WITH_MASKS, REQUEST_FAILURES[failure]())
    _streaming_plan_records(main_module, monkeypatch, tmp_path, pipeline_caplog, hub)
    naming = [
        record.getMessage()
        for record in pipeline_caplog.records
        if record.levelno == WARNING and HF_REPO in record.getMessage()
    ]
    assert len(naming) == 1, f"{len(naming)} WARNING records name {HF_REPO} under streaming --plan: {naming}"


# ====================== Help entry and docs row ======================


def test_plan_help_entry_names_the_models_entry():
    """REQ-PLANHF-BDRABCZUK-AD7CB6681A0C: the --plan help entry names the models entry."""
    actions = [action for action in cli.ChampollionPipeline().parser._actions if PLAN_OPTION in action.option_strings]
    assert len(actions) == 1, f"{len(actions)} parser arguments named --plan"
    assert MODELS_WORD.search(actions[0].help or ""), (
        f"the --plan help entry names no models entry: {actions[0].help!r}"
    )


def test_usage_plan_row_names_the_models_key():
    """REQ-PLANHF-BDRABCZUK-E6CDAAF4D3BB: the --plan row of the docs/usage.md option table names the `models` key."""
    rows = PLAN_ROW.findall((ROOT / "docs" / "usage.md").read_text(encoding="utf-8"))
    assert len(rows) == 1, f"docs/usage.md: {len(rows)} option table rows for --plan"
    assert "`models`" in rows[0], f"the docs/usage.md --plan row names no `models` key: {rows[0]!r}"
