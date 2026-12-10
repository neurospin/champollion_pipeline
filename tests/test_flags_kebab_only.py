"""Pin: the six stage scripts and champollion-pipeline show kebab-case long options only
(TASK-KEBAB-BDRABCZUK-581EC778C98D).

Requirements:
- REQ-KEBAB-BDRABCZUK-B82A21831538, -5E1B62C0CD0A, -88669EC8C5C4, -B1245336755E, -FA58B23FB063 (each stage flag
  declared with a deprecated underscore alias), under REQ-KEBAB-BDRABCZUK-92AA84EDBA0F (users see kebab-case
  flags) and REQ-KEBAB-BDRABCZUK-ABB051EF64EB (help shows the kebab spelling only): every long option of the
  parsers is kebab-case, every underscore spelling still accepted is a registered alias, and help names no alias.
- REQ-KEBAB-BDRABCZUK-3AC73E6E747F: no string literal of a stage module (docstrings left out) names the underscore
  spelling of a stage flag; the cortical_tiles forwarding tokens of the stage 2 modules are allowed.
- REQ-KEBAB-BDRABCZUK-50ED16CC801D: README.md, docs/usage.md, docs/workflow.md and src/champollion_pipeline/README.md
  name the stage options in kebab-case.
- REQ-KEBAB-BDRABCZUK-4401150ACA0B: docs/usage.md describes the deprecated underscore aliases.

Out of scope (user decision 2026-12-10): generate_labelling_qc, generate_masks, train_champollion and the flags
run_cortical_tiles forwards to cortical_tiles' own scripts, which keep their spelling.
"""

import ast
import re
from pathlib import Path

import pytest

from champollion_pipeline.cli import ChampollionPipeline
from champollion_pipeline.generate_champollion_config import GenerateChampollionConfig
from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.generate_snapshots import GenerateSnapshots
from champollion_pipeline.put_together_embeddings import PutTogetherEmbeddings
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles

pytestmark = pytest.mark.unit  # noqa: V107

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = REPO_ROOT / "src" / "champollion_pipeline"
FLAG_PREFIX = "--"

PARSER_CLASSES = (
    GenerateMorphologistGraphs,
    RunCorticalTiles,
    GenerateChampollionConfig,
    GenerateEmbeddings,
    PutTogetherEmbeddings,
    GenerateSnapshots,
    ChampollionPipeline,
)

# The underscore spellings of the stage options declared with a deprecated underscore alias (stages 2 to 6).
STAGE_UNDERSCORE_FLAGS = (
    "--path_to_graph",
    "--graph_label",
    "--path_sk_with_hull",
    "--sk_qc_path",
    "--sk_qc_input_only",
    "--labelling_session",
    "--champollion_loc",
    "--external_crops",
    "--cortical_version",
    "--output_path",
    "--morphologist_dir",
    "--embeddings_dir",
    "--cortical_tiles_dir",
    "--output_dir",
    "--reference_data_dir",
    "--umap_region",
    "--tiles_level",
    "--champollion_data_root",
)
UNDERSCORE_FLAG_PATTERN = re.compile(
    "(?:" + "|".join(re.escape(flag) for flag in STAGE_UNDERSCORE_FLAGS) + r")(?![A-Za-z0-9_-])"
)

# Modules of tools out of scope, which keep their own underscore options, and the alias helper itself.
OUT_OF_SCOPE_MODULES = ("generate_labelling_qc.py", "generate_masks.py", "train_champollion.py", "flag_aliases.py")
# cortical_tiles' own options, which the stage 2 modules forward to generate_sulcal_regions.py unchanged.
CORTICAL_TILES_FORWARDED = ("--path_to_graph", "--path_sk_with_hull", "--sk_qc_path")
STAGE2_MODULE_PREFIX = "run_cortical_tiles"

DOC_FILES = ("README.md", "docs/usage.md", "docs/workflow.md", "src/champollion_pipeline/README.md")
# A doc line naming one of these is about a tool that keeps its own spelling, or describes the deprecated aliases.
DOC_LINE_EXEMPTIONS = (
    "generate_labelling_qc",
    "champollion-labelling-qc",
    "generate_masks",
    "train_champollion",
    "champollion-train",
    "generate_sulcal_regions",
    "generate_umap_reference",
    "compare",
    "run_cka",
    "deprecated",
)
USAGE_DOC = REPO_ROOT / "docs" / "usage.md"


def _class_id(cls) -> str:
    return cls.__name__


def _kebab(flag: str) -> str:
    return FLAG_PREFIX + flag[len(FLAG_PREFIX) :].replace("_", "-")


def _underscore_keys(parser) -> list[str]:
    """Every long option string the parser accepts that holds an underscore."""
    return sorted(key for key in parser._option_string_actions if key.startswith(FLAG_PREFIX) and "_" in key)


@pytest.mark.parametrize("parser_cls", PARSER_CLASSES, ids=_class_id)
def test_help_long_options_are_kebab(parser_cls):
    parser = parser_cls().parser
    shown = [option for action in parser._actions for option in action.option_strings if option.startswith("--")]
    assert [option for option in shown if "_" in option] == []


@pytest.mark.parametrize("parser_cls", PARSER_CLASSES, ids=_class_id)
def test_underscore_option_strings_are_registered_aliases(parser_cls):
    parser = parser_cls().parser
    actions = parser._option_string_actions
    not_aliases = [
        key
        for key in _underscore_keys(parser)
        if actions.get(_kebab(key)) is not actions[key] or actions[key].option_strings != [_kebab(key)]
    ]
    assert not_aliases == []


@pytest.mark.parametrize("parser_cls", PARSER_CLASSES, ids=_class_id)
def test_help_names_no_underscore_alias(parser_cls):
    parser = parser_cls().parser
    help_text = parser.format_help()
    named = [key for key in _underscore_keys(parser) if re.search(re.escape(key) + r"(?![A-Za-z0-9_-])", help_text)]
    assert named == []


def _string_literals(tree: ast.AST) -> list[str]:
    """The str constants of tree, f-string parts included, docstrings (bare string statements) left out."""
    docstrings = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def _stage_modules() -> list[Path]:
    return sorted(path for path in PACKAGE_DIR.rglob("*.py") if path.name not in OUT_OF_SCOPE_MODULES)


def _offending_literals(path: Path) -> list[str]:
    literals = _string_literals(ast.parse(path.read_text(encoding="utf-8")))
    allowed = CORTICAL_TILES_FORWARDED if path.name.startswith(STAGE2_MODULE_PREFIX) else ()
    return [text for text in literals if text not in allowed and UNDERSCORE_FLAG_PATTERN.search(text)]


def test_stage_messages_name_no_underscore_stage_flag():
    offending = {
        str(path.relative_to(REPO_ROOT)): found for path in _stage_modules() if (found := _offending_literals(path))
    }
    assert offending == {}


@pytest.mark.parametrize("doc", DOC_FILES)
def test_docs_name_stage_options_in_kebab_case(doc):
    lines = (REPO_ROOT / doc).read_text(encoding="utf-8").splitlines()
    offending = [
        f"{number}: {line.strip()}"
        for number, line in enumerate(lines, start=1)
        if UNDERSCORE_FLAG_PATTERN.search(line) and not any(word in line for word in DOC_LINE_EXEMPTIONS)
    ]
    assert offending == []


def test_usage_states_underscore_spelling_is_deprecated_alias():
    lines = USAGE_DOC.read_text(encoding="utf-8").splitlines()
    describing = [
        line
        for line in lines
        if all(word in line.lower() for word in ("deprecated", "alias", "underscore")) and "WARNING" in line
    ]
    assert describing, (
        "docs/usage.md has no line stating that underscore spellings are deprecated aliases logging a WARNING"
    )
