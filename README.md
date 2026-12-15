# `febprep` — Deterministic FEBio 4.13 Preprocessing Pipeline

`febprep` is a deterministic, schema-validated preprocessing pipeline for a self-correcting FEBio simulation agent:

**STL + parameter map + `spec.yaml` → validated `.feb` (format 4.0) + `manifest.json`**

It is pinned to **FEBio 4.13.0** (`C:/Program Files/FEBioStudio/bin/febio4.exe`) and grounds every emitted XML tag in `templates/reference_static.feb`, `templates/reference_prescribed.feb`, and the bundled FEBio 4.13.0 User Manual.

---

## Setup

Requires Python **3.12** via `uv`. Optional extras (`repair` for `pymeshfix`, `testdata` for `thingi10k`) are never required by the core pipeline.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --only-binary :all: gmsh meshio trimesh numpy scipy lxml pydantic pyyaml pytest hatchling
uv pip install --python .venv\Scripts\python.exe --no-deps --no-build-isolation -e .
```

Optional extras:
```powershell
uv pip install --python .venv\Scripts\python.exe --only-binary :all: thingi10k
# Optional advanced STL repair extra (only if wheel is available for your platform):
uv pip install --python .venv\Scripts\python.exe --only-binary :all: pymeshfix
```

---

## CLI Usage

```powershell
# Full pipeline (check -> repair -> mesh -> quality -> resample -> select -> write -> validate -> smoke)
febprep run examples/thingi10k_linear_z/spec.yaml --out runs/thingi10k_linear_z/

# Skip FEBio smoke run
febprep run examples/thingi10k_linear_z/spec.yaml --no-smoke

# Export JSON Schema with numerical/physics tier metadata
febprep schema --out spec.schema.json

# Individual stages
febprep check-stl model.stl --units-length mm
febprep repair-stl raw.stl clean.stl --units-length mm --policy conservative
febprep mesh clean.stl --target-size 3.0 --element-type tet4 --out mesh.vtu
febprep quality mesh.vtu
febprep resample spec.yaml --mesh mesh.vtu
febprep select spec.yaml --mesh mesh.vtu
febprep write spec.yaml --mesh mesh.vtu --out model.feb
febprep validate model.feb --spec spec.yaml
febprep smoke model.feb --max-steps 2
```

Every run writes a self-contained timestamped directory under `runs/<case>/<timestamp>/`:
- `spec.yaml` — frozen input spec snapshot
- `repaired.stl` — canonical / repaired STL surface
- `mesh.vtu` — volume mesh artifact
- `<case>.feb` — deterministic FEBio 4.0 XML (generated via `lxml` only)
- `validation.json` — static validation report
- `<case>_smoke.log` — FEBio smoke-run log (when smoke enabled)
- `manifest.json` — tool versions, SHA-256 hashes, repair log, mesh/quality summaries, validation, and smoke result (always written, including on failure)

---

## `spec.yaml` Reference & Parameter Tiers

Every parameter in `spec.yaml` is tagged with a **`tier`** in the Pydantic model and exported JSON Schema (`febprep schema`):
- **`numerical`**: safe for automated editing by a downstream solver-retry agent (mesh sizing, tet order, time stepper, nonlinear tolerances, repair policy/limits, resampling method).
- **`physics`**: requires human approval (units, geometry path, material constitutive model/constants/mappings, BCs, loads, load curves).

Use `febprep.spec.assert_numerical_only_edit(old_spec, new_spec)` in downstream agents to enforce this boundary programmatically (`E_SPEC_TIER_VIOLATION`).

| Section | Field | Tier | Notes |
| --- | --- | --- | --- |
| Root | `version`, `case_name` | `physics` | Schema version `"1.0"` |
| `units` | `length`, `force`, `mass`, `time`, `stl_scale` | `physics` | **Mandatory** Newtonian-consistent system (`F = m·L/t²`). Recommended: `mm`, `N`, `tonne`, `s` (stress in `MPa`). Never guessed. |
| `geometry` | `stl_path`, `allow_multiple_components` | `physics` | Input STL surface |
| `geometry` | `repair_policy`, `max_volume_change_pct`, `bbox_warn_min_mm`, `bbox_warn_max_mm` | `numerical` | `none`, `conservative`, or `strict`; bbox checks emit warnings (`W_STL_BBOX_PLAUSIBILITY`) |
| `mesh` | `element_type`, `target_size`, `min_size`, `max_size`, `size_field`, `algorithm_3d`, `optimize_netgen`, `seed`, `quality_thresholds` | `numerical` | `tet4` (default) or `tet10`; single-threaded seeded Gmsh |
| `fields[]` | `name`, `file`, `type`, `columns`, `units`, `value_scale`, `coord_scale` | `physics` | `per-element` or `per-point` CSV |
| `fields[]` | `resample_method`, `idw_k`, `idw_power`, `max_distance`, `min_coverage` | `numerical` | `nearest` or `idw`; fails with `E_FIELD_COVERAGE_LOW` below `min_coverage` |
| `materials[]` | `name`, `type`, `parameters` | `physics` | `isotropic elastic` or `neo-Hookean`; each parameter is a constant or `{field, mapping: identity\|linear\|power_law, scale, exponent, offset, clamp_min, clamp_max}` emitted via `<MeshData><ElementData>` |
| `regions[]` | `name`, `tag`, `material`, `selector` | `physics` | Maps volume regions (optionally split by a geometric selector) to materials |
| `boundary_conditions[]` | `name`, `type`, `selector`, `dofs`, `value`, `load_curve`, `relative` | `physics` | `zero_displacement` or `prescribed_displacement` |
| `loads[]` | `name`, `type`, `selector`, `magnitude`, `vector`, `dof`, `load_curve`, `linear` | `physics` | `pressure`, `traction`, or `nodal_load` (`symmetric_stiffness` is `numerical`) |
| `load_curves[]` | `id`, `interpolate`, `extend`, `points` | `physics` | `LINEAR`, `STEP`, or `SMOOTH` |
| `solver` | `analysis` | `physics` | `STATIC` |
| `solver` | `time_steps`, `step_size`, `max_refs`, `max_ups`, `dtol`, `etol`, `rtol`, `lstol`, `qn_method`, `time_stepper.*` | `numerical` | Nonlinear solver & auto-time-stepper controls |
| `output` | `plot_variables`, `log_node_data`, `log_element_data` | `numerical` | `.xplt` variables and plain-text `<logfile>` data records |

---

## Error & Warning Code Table

| Code | Severity | Stage | Meaning |
| --- | --- | --- | --- |
| `E_SPEC_INVALID` | error | `spec` | Malformed YAML, missing required field, or invalid cross-reference in `spec.yaml` |
| `E_SPEC_TIER_VIOLATION` | error | `spec` | Automated edit modified one or more `physics`-tier parameters |
| `E_UNITS_MISSING` | error | `spec` | `units` block or `units.length` omitted |
| `E_UNITS_INVALID` | error | `spec` | Unsupported unit name or non-positive `stl_scale` |
| `E_UNITS_INCONSISTENT` | error | `spec` | Units violate `force = mass * length / time^2` |
| `E_FEBIO_NOT_FOUND` | error | `smoke_run` | Configured `febio4.exe` executable does not exist |
| `E_FEBIO_VERSION_MISMATCH` | error | `smoke_run` | Detected FEBio version differs from `config.yaml` pinned version (`4.13.0`) |
| `E_STL_LOAD_FAILED` | error | `stl_check` | STL file missing or unreadable |
| `E_STL_EMPTY` | error | `stl_check` | STL contains 0 vertices or 0 faces |
| `E_STL_NOT_WATERTIGHT` | error | `stl_check` | Open boundary edges or inconsistent face winding |
| `E_STL_NON_MANIFOLD` | error | `stl_check` | Edges shared by more than 2 triangles |
| `E_STL_SELF_INTERSECTING` | error | `stl_check` | Non-adjacent triangle-triangle intersections detected |
| `E_STL_MULTIPLE_COMPONENTS` | error | `stl_check` | Disconnected surface components when `allow_multiple_components: false` |
| `E_STL_DEGENERATE_FACES` | error | `stl_check` | Zero-area or duplicate-vertex triangles |
| `E_STL_REPAIR_FAILED` | error | `stl_repair` | Repair process failed unexpectedly |
| `E_STL_REPAIR_VOL_DRIFT` | error | `stl_repair` | Repair altered enclosed volume by more than `max_volume_change_pct` |
| `W_STL_BBOX_PLAUSIBILITY` | warning | `stl_check` | Bounding box max extent outside typical `[bbox_warn_min_mm, bbox_warn_max_mm]` |
| `W_STL_MULTIPLE_COMPONENTS` | warning | `stl_check` | Multiple components present (explicitly permitted by spec) |
| `E_MESH_GENERATION_FAILED` | error | `mesher` | Gmsh failed to generate a 3D mesh |
| `E_MESH_EMPTY` | error | `mesher` | Mesh has 0 elements or 0 nodes |
| `E_MESH_NEG_JACOBIAN` | error | `quality` / `feb_validate` | Inverted tetrahedral element(s) with negative Jacobian |
| `E_MESH_DEGENERATE_ELEMENT` | error | `feb_writer` | Zero-volume element that cannot be fixed by orientation flip |
| `E_MESH_QUALITY_ASPECT_RATIO` | error | `quality` | Worst element aspect ratio exceeds threshold |
| `E_MESH_QUALITY_DIHEDRAL` | error | `quality` | Minimum dihedral angle below threshold |
| `E_MESH_QUALITY_JACOBIAN` | error | `quality` | Minimum scaled Jacobian below threshold |
| `E_MESH_QUALITY_VOLUME` | error | `quality` | Element volume below `min_volume` |
| `E_ELEM_SURF_MISMATCH` | error | `feb_validate` | Surface face order (`tri3`/`tri6`) does not match volume element order (`tet4`/`tet10`) |
| `E_FIELD_FILE_NOT_FOUND` | error | `fields` | Field CSV file missing |
| `E_FIELD_COLUMN_MISSING` | error | `fields` | Configured `x`/`y`/`z`/`value` column absent from CSV |
| `E_FIELD_NAN_OR_INF` | error | `fields` | Non-numeric, NaN, or Inf value in CSV or mapped parameter |
| `E_FIELD_COVERAGE_LOW` | error | `fields` | Resampled coverage fraction below `min_coverage` |
| `E_FIELD_EMPTY` | error | `fields` | CSV contains 0 data rows |
| `E_FIELD_MAPPING_INVALID` | error | `fields` | Invalid mapping parameters (e.g. fractional power of negative number) |
| `W_FIELD_CLAMPED` | warning | `fields` | Mapped values clamped to `[clamp_min, clamp_max]` (counts logged in manifest) |
| `E_SELECTOR_UNKNOWN_TYPE` | error | `selectors` | Unregistered selector type |
| `E_SELECTOR_INVALID` | error | `selectors` | Invalid selector parameters (e.g. zero-length normal vector) |
| `E_EMPTY_NODESET` | error | `selectors` / `feb_validate` | NodeSet contains 0 nodes |
| `E_EMPTY_SURFACE` | error | `selectors` / `feb_validate` | Surface contains 0 faces |
| `E_XML_MALFORMED` | error | `feb_validate` | `.feb` XML syntax error or wrong root tag |
| `E_TEMPLATE_NOT_FOUND` | error | `feb_writer` | Reference `.feb` template path missing |
| `E_REF_MISSING_MATERIAL` | error | `feb_validate` | Domain references undefined material |
| `E_REF_MISSING_NODESET` | error | `feb_validate` | BC or nodal load references undefined NodeSet |
| `E_REF_MISSING_SURFACE` | error | `feb_validate` | Surface load references undefined Surface |
| `E_REF_MISSING_LOADCURVE` | error | `feb_validate` | BC or load `lc` references undefined `load_controller` |
| `E_REF_MISSING_DOMAIN` | error | `feb_validate` | `SolidDomain` or `ElementData` references undefined `<Elements>` |
| `E_REF_MISSING_ELEMENTDATA` | error | `feb_validate` | Mapped parameter (`type="map"`) references undefined `<ElementData>` |
| `E_NO_CONSTRAINTS` | error | `feb_validate` | Zero displacement DOFs constrained |
| `E_RIGID_BODY_MOTION` | error | `feb_validate` | Constrained DOFs leave ≥1 unconstrained rigid-body mode (6-DOF SVD rank < 6) |
| `E_MATERIAL_PARAM_OUT_OF_RANGE` | error | `feb_validate` | `E`, `v`, or `density` outside physically valid bounds |
| `E_SMOKE_TIMEOUT` | error | `smoke_run` | FEBio exceeded `smoke_timeout_seconds` |
| `E_SMOKE_FAILED` | error | `smoke_run` | FEBio exited non-zero or did not report `NORMAL TERMINATION` |

---

## How to Add a New BC / Load Selector Type

Geometric selectors use a registry in `src/febprep/selectors.py` paired with a discriminated Pydantic union in `src/febprep/spec.py`. To add a new selector (for example, `cylinder`):

1. **Define the Pydantic schema** in `src/febprep/spec.py`:
   ```python
   class CylinderSelectorSpec(StrictModel):
       type: Literal["cylinder"] = Field(default="cylinder", json_schema_extra=_tier("physics"))
       axis_point: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
       axis_direction: tuple[float, float, float] = Field(..., json_schema_extra=_tier("physics"))
       radius: float = Field(..., gt=0.0, json_schema_extra=_tier("physics"))
       height: float = Field(..., gt=0.0, json_schema_extra=_tier("physics"))
       boundary_only: bool = Field(default=True, json_schema_extra=_tier("physics"))
   ```
   Add `CylinderSelectorSpec` to the `SelectorSpec = Union[...]` alias.

2. **Implement node, surface, (and optional element) resolver functions** in `src/febprep/selectors.py`:
   ```python
   def _select_nodes_cylinder(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
       ...  # return 1D int64 array of 0-based node indices

   def _select_surface_cylinder(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
       ...  # return 1D int64 array of 0-based indices into mesh.surface_faces

   def _select_elements_cylinder(mesh: VolumeMesh, spec: SelectorSpec) -> np.ndarray:
       ...  # optional: return 0-based volume element indices for RegionSpec.selector
   ```

3. **Register it** with `register_selector`:
   ```python
   register_selector(
       "cylinder",
       nodes=_select_nodes_cylinder,
       surface=_select_surface_cylinder,
       elements=_select_elements_cylinder,
   )
   ```

4. **Add unit tests** in `tests/test_fields_selectors.py` covering non-empty selection and empty-selection failure (`E_EMPTY_NODESET` / `E_EMPTY_SURFACE`). No changes to `feb_writer.py`, `feb_validate.py`, or `pipeline.py` are needed.

---

## Examples

| Example | Type | Description |
| --- | --- | --- |
| `examples/thingi10k_linear_z/spec.yaml` | Good | Thingi10K `37322` with synthetic linear-z Young's modulus (`<MeshData><ElementData>`, IDW resampling) |
| `examples/thingi10k_two_region/spec.yaml` | Good | Thingi10K `37627` split into 2 material regions by a `z=20` plane (`neo-Hookean` + `isotropic elastic`) |
| `examples/thingi10k_prescribed/spec.yaml` | Good | Thingi10K `37865` with `zero_displacement` + `prescribed_displacement` |
| `examples/bologna_femur/spec.yaml` | Good | Bologna cadaveric left femur (`P80L.stl`, mm) + resampled per-element `E` (`MPa`, verified from `BBCT-hip.docx` & `E_values_Left.csv`) |
| `examples/hard_nonlinear_block/spec.yaml` | Hard nonlinear | Near-incompressible `neo-Hookean` (`v=0.495`) under 65% compressive strain in coarse steps to reproduce convergence failure (`E_SMOKE_FAILED`) for future solver-retry agents |
| `examples/broken_open_stl/spec.yaml` | Broken | Thingi10K `39585` (open mesh) → `E_STL_NOT_WATERTIGHT` |
| `examples/broken_self_intersecting/spec.yaml` | Broken | Thingi10K `37217` (self-intersecting) → `E_STL_SELF_INTERSECTING` |
| `examples/broken_non_manifold/spec.yaml` | Broken | Thingi10K `37221` (non-manifold) → `E_STL_NON_MANIFOLD` |
| `examples/broken_low_coverage/spec.yaml` | Broken | Field CSV placed outside mesh bbox → `E_FIELD_COVERAGE_LOW` |

## React UI & Flask API (with Force Distribution Heatmap)

A lightweight Flask API (`api/app.py`) and offline-ready React 18 workbench (`UI/`) are included to browse inputs/specs, run the `febprep` engine, inspect manifests/diagnostics, and view a dedicated **Force Distribution Heatmap** (2D XY/XZ/YZ spatial projections with force vectors + 3D rotatable force view + FEBio reaction forces + static equilibrium check + PNG export):

```powershell
# Optional UI/API wheels (already installed in .venv if using `ui` extra)
uv pip install --python .venv\Scripts\python.exe --only-binary :all: flask flask-cors

# Launch Flask API + React UI (no Node.js required)
.\.venv\Scripts\python.exe -m api.app
```

Then open `http://127.0.0.1:5000` in your browser (and `http://127.0.0.1:5000/explainer` for the visual step-by-step pipeline walkthrough with pre-run Bologna femur and Thingi10K figures). Every completed run also saves a separate `force_heatmap.json` artifact alongside `manifest.json` and exposes it at `GET /api/runs/<case>/<timestamp>/force-heatmap`.

---

## Datasets & Running Examples

Download scripts populate `data/` (gitignored):

```powershell
# 1. Thingi10K (3 clean + 3 broken STLs + synthetic linear-z CSV)
python scripts/download_thingi10k.py

# 2. Bologna cadaveric femur (selective HTTP Range download from AMSActa.zip)
python scripts/download_bologna_femur.py --side Left --protocol P80

# 3. Deliberately hard nonlinear block STL (near-incompressible neo-Hookean, large displacement)
python scripts/generate_hard_nonlinear_block.py
```

Run the test suite:
```powershell
pytest -v
```
