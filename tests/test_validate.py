"""Unit and negative error-code tests for feb_validate.py."""

from __future__ import annotations

from pathlib import Path

from lxml import etree

from febprep.errors import ErrorCode
from febprep.feb_validate import validate_feb
from febprep.spec import UnitsSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
REF_STATIC = REPO_ROOT / "templates" / "reference_static.feb"
REF_PRESCRIBED = REPO_ROOT / "templates" / "reference_prescribed.feb"


def _mutate_ref(tmp_path: Path, name: str, mutate_fn) -> Path:
    tree = etree.parse(str(REF_STATIC))
    mutate_fn(tree.getroot())
    out = tmp_path / name
    tree.write(str(out), xml_declaration=True, encoding="UTF-8", pretty_print=True)
    return out


def test_reference_templates_pass_validation() -> None:
    units = UnitsSpec(length="mm", force="N", mass="tonne", time="s")
    rep1 = validate_feb(REF_STATIC, units=units)
    assert rep1.passed, rep1.diagnostics
    assert rep1.rbm_rank == 6

    rep2 = validate_feb(REF_PRESCRIBED, units=units)
    assert rep2.passed, rep2.diagnostics
    assert rep2.rbm_rank == 6


def test_malformed_xml_error(tmp_path: Path) -> None:
    bad = tmp_path / "broken.feb"
    bad.write_text("<febio_spec><unclosed>", encoding="utf-8")
    rep = validate_feb(bad)
    assert not rep.passed
    assert ErrorCode.E_XML_MALFORMED in rep.error_codes


def test_inverted_tet_produces_neg_jacobian(tmp_path: Path) -> None:
    def invert_first(root: etree._Element) -> None:
        e = root.find("Mesh/Elements/elem")
        assert e is not None and e.text
        n0, n1, n2, n3 = e.text.split(",")
        e.text = f"{n0},{n2},{n1},{n3}"

    p = _mutate_ref(tmp_path, "inverted.feb", invert_first)
    rep = validate_feb(p)
    assert not rep.passed
    assert ErrorCode.E_MESH_NEG_JACOBIAN in rep.error_codes


def test_missing_nodeset_ref_error(tmp_path: Path) -> None:
    def break_ns(root: etree._Element) -> None:
        bc = root.find("Boundary/bc")
        assert bc is not None
        bc.set("node_set", "DoesNotExist")

    p = _mutate_ref(tmp_path, "missing_ns.feb", break_ns)
    rep = validate_feb(p)
    assert not rep.passed
    assert ErrorCode.E_REF_MISSING_NODESET in rep.error_codes


def test_missing_surface_and_loadcurve_and_material_refs(tmp_path: Path) -> None:
    def break_refs(root: etree._Element) -> None:
        sl = root.find("Loads/surface_load")
        assert sl is not None
        sl.set("surface", "GhostSurface")
        p = sl.find("pressure")
        assert p is not None
        p.set("lc", "999")
        dom = root.find("MeshDomains/SolidDomain")
        assert dom is not None
        dom.set("mat", "GhostMat")

    p = _mutate_ref(tmp_path, "missing_refs.feb", break_refs)
    rep = validate_feb(p)
    assert not rep.passed
    codes = set(rep.error_codes)
    assert ErrorCode.E_REF_MISSING_SURFACE in codes
    assert ErrorCode.E_REF_MISSING_LOADCURVE in codes
    assert ErrorCode.E_REF_MISSING_MATERIAL in codes


def test_elem_surface_type_mismatch(tmp_path: Path) -> None:
    def change_tri3_to_tri6(root: etree._Element) -> None:
        for tri in root.findall("Mesh/Surface/tri3"):
            tri.tag = "tri6"

    p = _mutate_ref(tmp_path, "mismatch.feb", change_tri3_to_tri6)
    rep = validate_feb(p)
    assert not rep.passed
    assert ErrorCode.E_ELEM_SURF_MISMATCH in rep.error_codes


def test_empty_nodeset_and_surface(tmp_path: Path) -> None:
    def empty_sets(root: etree._Element) -> None:
        ns = root.find("Mesh/NodeSet")
        assert ns is not None
        ns.text = ""
        surf = root.find("Mesh/Surface")
        assert surf is not None
        surf.clear()
        surf.set("name", "PressureSurface")

    p = _mutate_ref(tmp_path, "empty_sets.feb", empty_sets)
    rep = validate_feb(p)
    assert not rep.passed
    codes = set(rep.error_codes)
    assert ErrorCode.E_EMPTY_NODESET in codes
    assert ErrorCode.E_EMPTY_SURFACE in codes


def test_unconstrained_and_underconstrained_rbm_checks(tmp_path: Path) -> None:
    def remove_bc(root: etree._Element) -> None:
        b = root.find("Boundary")
        assert b is not None
        root.remove(b)

    p_none = _mutate_ref(tmp_path, "no_bc.feb", remove_bc)
    rep_none = validate_feb(p_none)
    assert not rep_none.passed
    assert ErrorCode.E_NO_CONSTRAINTS in rep_none.error_codes

    # Single node fixed in x,y,z -> rank 3 < 6 -> free rotations -> E_RIGID_BODY_MOTION
    def pin_one_node(root: etree._Element) -> None:
        ns = root.find("Mesh/NodeSet")
        assert ns is not None
        ns.text = "1"

    p_one = _mutate_ref(tmp_path, "one_node_bc.feb", pin_one_node)
    rep_one = validate_feb(p_one)
    assert not rep_one.passed
    assert ErrorCode.E_RIGID_BODY_MOTION in rep_one.error_codes
    assert rep_one.rbm_rank == 3


def test_material_parameter_out_of_range(tmp_path: Path) -> None:
    def bad_mat(root: etree._Element) -> None:
        v = root.find("Material/material/v")
        assert v is not None
        v.text = "0.55"
        e = root.find("Material/material/E")
        assert e is not None
        e.text = "-5.0"

    p = _mutate_ref(tmp_path, "bad_mat.feb", bad_mat)
    rep = validate_feb(p, units=UnitsSpec(length="mm", force="N", mass="tonne", time="s"))
    assert not rep.passed
    assert ErrorCode.E_MATERIAL_PARAM_OUT_OF_RANGE in rep.error_codes


def test_missing_elementdata_map_ref(tmp_path: Path) -> None:
    def map_missing(root: etree._Element) -> None:
        e = root.find("Material/material/E")
        assert e is not None
        e.set("type", "map")
        e.text = "nonexistent_map"

    p = _mutate_ref(tmp_path, "missing_map.feb", map_missing)
    rep = validate_feb(p)
    assert not rep.passed
    assert ErrorCode.E_REF_MISSING_ELEMENTDATA in rep.error_codes
