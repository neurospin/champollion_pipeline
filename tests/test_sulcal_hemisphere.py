"""Hemisphere of a sulcal graph from the hemisphere attribute of the graph discovery.

Morphologist names a sulcal graph ``<L|R><subject>[_<session>].arg``
(see generate_labelling_qc); discover_graphs reads the side from the hemi-L/hemi-R entity or the first character, never
from a ``_r``/``right`` substring elsewhere in the name (audit H4).
TASK-PATTERNS-BDRABCZUK-C53583AE2653, TASK-ARGDISC-BDRABCZUK-AACEA4B5776D (white mesh by attributes); requirements
named per class. Synthetic file names and empty files only.

TASK-SCANKEY-BDRABCZUK-9F232A76755F (user request 2026-12-07): the per-subject hemisphere lists
(find_sulcal_graphs_by_hemi, find_sulcal_graph_items_by_hemi) are used by tests only since stage 6 reads its scans from
scan_rows.list_scan_graphs; they are deleted with their tests.
"""

import pytest

from champollion_pipeline.snapshot_types import sulcal
from champollion_pipeline.snapshot_types.sulcal import discover_sulcal_graphs, find_white_mesh, graph_path

SUBJECT = "sub_r001"

# Left graphs whose name holds "_r", "right" or a lowercase leading "r" after the side letter.
LEFT_NAMES = ["Lsub_r001.arg", "Lsub-01_run-1.arg", "Lright_sulci.arg", "Lrsub.arg"]
RIGHT_NAMES = ["Rsub_l001.arg", "Rsub-01_run-1.arg", "Rleft_sulci.arg"]
# No capital L or R as first character.
NO_SIDE_NAMES = ["sub_Rwhite.arg", "right_folds.arg", "rsub-01.arg", "lsub-01.arg", "graph.arg", "_Lsub.arg"]


def _graph(morphologist_dir, name, subject=SUBJECT):
    """Create an empty graph under a Morphologist 6.0 analysis folder and return its path."""
    analysis = morphologist_dir / subject / "t1mri" / "default_acquisition" / "0"
    folds = analysis / "folds" / "3.1"
    folds.mkdir(parents=True, exist_ok=True)
    path = folds / name
    path.touch()
    return path


def _both_meshes(graph_path):
    """Create the left and right white meshes of the graph's analysis folder."""
    mesh_dir = graph_path.parent.parent.parent / "segmentation" / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / f"{SUBJECT}_Lwhite.gii").touch()
    (mesh_dir / f"{SUBJECT}_Rwhite.gii").touch()


def _white_mesh(morphologist_dir, graph):
    """find_white_mesh of ``graph`` with the attributes its discover_graphs item carries."""
    (item,) = [
        i for i in discover_sulcal_graphs(str(morphologist_dir)) if graph_path(str(morphologist_dir), i) == str(graph)
    ]
    return find_white_mesh(str(graph), item.attributes)


class TestWhiteMeshBySideLetter:
    """REQ-PATTERNS-BDRABCZUK-05B561EEB610."""

    @pytest.mark.parametrize("name", LEFT_NAMES)
    def test_leading_l_selects_lwhite(self, tmp_path, name):
        graph = _graph(tmp_path, name)
        _both_meshes(graph)
        assert _white_mesh(tmp_path, graph).endswith(f"{SUBJECT}_Lwhite.gii")

    @pytest.mark.parametrize("name", RIGHT_NAMES)
    def test_leading_r_selects_rwhite(self, tmp_path, name):
        graph = _graph(tmp_path, name)
        _both_meshes(graph)
        assert _white_mesh(tmp_path, graph).endswith(f"{SUBJECT}_Rwhite.gii")


class TestGraphWithoutSideLetter:
    """REQ-PATTERNS-BDRABCZUK-80C80C99DA42."""

    @pytest.mark.parametrize("name", NO_SIDE_NAMES)
    def test_white_mesh_is_none(self, tmp_path, name):
        """REQ-PATTERNS-BDRABCZUK-80C80C99DA42."""
        graph = _graph(tmp_path, name)
        _both_meshes(graph)
        assert _white_mesh(tmp_path, graph) is None


class TestPerSubjectHemisphereListsRemoved:
    """The per-subject hemisphere list functions are deleted (TASK-SCANKEY-BDRABCZUK-9F232A76755F)."""

    def test_find_sulcal_graphs_by_hemi_is_not_defined(self):
        """REQ: snapshot_types.sulcal defines no find_sulcal_graphs_by_hemi (user request 2026-12-07)."""
        assert not hasattr(sulcal, "find_sulcal_graphs_by_hemi")

    def test_find_sulcal_graph_items_by_hemi_is_not_defined(self):
        """REQ: snapshot_types.sulcal defines no find_sulcal_graph_items_by_hemi (its only caller is deleted)."""
        assert not hasattr(sulcal, "find_sulcal_graph_items_by_hemi")
