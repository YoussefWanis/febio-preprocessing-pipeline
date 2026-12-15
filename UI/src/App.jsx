/* Main febprep React 18 Workbench UI */

const { useState, useEffect, useCallback } = React;

function StatusPill({ status }) {
  if (status === "passed" || status === true) return <span className="pill pill-ok">PASSED</span>;
  if (status === "failed" || status === false) return <span className="pill pill-err">FAILED</span>;
  return <span className="pill pill-warn">{String(status || "UNKNOWN")}</span>;
}

function CategoryPill({ category }) {
  if (category === "good") return <span className="pill pill-ok">good</span>;
  if (category === "hard_nonlinear") return <span className="pill pill-warn">hard</span>;
  return <span className="pill pill-err">broken</span>;
}

function App() {
  const [health, setHealth] = useState(null);
  const [examples, setExamples] = useState([]);
  const [runs, setRuns] = useState([]);

  const [selectedExample, setSelectedExample] = useState(null);
  const [specYaml, setSpecYaml] = useState("");
  const [parsedSpec, setParsedSpec] = useState(null);
  const [specCheck, setSpecCheck] = useState(null);

  const [runSmoke, setRunSmoke] = useState(true);
  const [smokeSteps, setSmokeSteps] = useState(2);
  const [includeReactions, setIncludeReactions] = useState(true);
  const [numericalOnly, setNumericalOnly] = useState(false);

  const [running, setRunning] = useState(false);
  const [activeTab, setActiveTab] = useState("inputs");
  const [activeRun, setActiveRun] = useState(null);
  const [runError, setRunError] = useState(null);

  const refreshRuns = useCallback(async () => {
    const r = await fetch("/api/runs");
    if (r.ok) {
      const data = await r.json();
      setRuns(data.runs || []);
    }
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [hRes, eRes] = await Promise.all([fetch("/api/health"), fetch("/api/examples")]);
        if (hRes.ok) setHealth(await hRes.json());
        if (eRes.ok) {
          const eData = await eRes.json();
          const list = eData.examples || [];
          setExamples(list);
          if (list.length > 0) {
            setSelectedExample(list[0]);
            setSpecYaml(list[0].raw_yaml);
            setParsedSpec(list[0].spec);
          }
        }
        await refreshRuns();
      } catch (err) {
        setRunError({ code: "E_API_CONNECT", message: String(err) });
      }
    })();
  }, [refreshRuns]);

  const handleSelectExample = (ex) => {
    setSelectedExample(ex);
    setSpecYaml(ex.raw_yaml);
    setParsedSpec(ex.spec);
    setSpecCheck(null);
    setRunError(null);
    setActiveTab("inputs");
  };

  const handleLoadRun = async (runItem) => {
    setRunError(null);
    const res = await fetch(`/api/runs/${encodeURIComponent(runItem.case_name)}/${encodeURIComponent(runItem.timestamp)}`);
    if (!res.ok) return;
    const data = await res.json();
    setActiveRun(data);
    if (data.spec_yaml) setSpecYaml(data.spec_yaml);
    setActiveTab("results");
  };

  const handleValidateSpec = async () => {
    const res = await fetch("/api/validate-spec", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        spec_yaml: specYaml,
        base_example: selectedExample ? selectedExample.id : null,
      }),
    });
    const data = await res.json();
    setSpecCheck(data);
    if (data.valid && data.spec) setParsedSpec(data.spec);
  };

  const handleRunEngine = async () => {
    setRunning(true);
    setRunError(null);
    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          example: selectedExample ? selectedExample.id : null,
          spec_yaml: specYaml,
          run_smoke: runSmoke,
          smoke_steps: Number(smokeSteps),
          include_reaction_forces: includeReactions,
          numerical_only: numericalOnly,
        }),
      });
      const data = await res.json();
      if (!data.ok && data.error) {
        setRunError(data.error);
      }
      if (data.manifest || data.force_heatmap) {
        setActiveRun({
          run_id: data.run_id,
          case_name: data.case_name,
          timestamp: data.timestamp,
          manifest: data.manifest,
          force_heatmap: data.force_heatmap,
          spec_yaml: data.spec_yaml,
          artifacts: data.manifest ? Object.keys(data.manifest.file_hashes_sha256 || {}) : [],
        });
        setActiveTab(data.ok && data.force_heatmap ? "heatmap" : "results");
      }
      await refreshRuns();
    } catch (err) {
      setRunError({ code: "E_RUN_REQUEST", message: String(err) });
    } finally {
      setRunning(false);
    }
  };

  const manifest = activeRun?.manifest || null;
  const heatmap = activeRun?.force_heatmap || null;

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand">
          <h1>febprep Workbench</h1>
          <span className="brand-sub">Deterministic STL + Parameter Map → FEBio 4.0 Pipeline</span>
        </div>
        <div className="topbar-meta">
          <a href="/explainer" className="btn" style={{ textDecoration: "none" }}>
            How It Works (Visual Explainer)
          </a>
          {health ? (
            <>
              <span className="pill pill-ok">API Online</span>
              <span className="pill pill-info">FEBio {health.febio?.pinned_version}</span>
              <span className="pill pill-numerical">Python {health.tool_versions?.python}</span>
              <span className="pill pill-numerical">Gmsh {health.tool_versions?.gmsh}</span>
            </>
          ) : (
            <span className="pill pill-warn">Connecting...</span>
          )}
        </div>
      </header>

      <div className="workspace">
        {/* Left Sidebar */}
        <aside className="sidebar">
          <div className="sidebar-section">
            <h2>Example Cases ({examples.length})</h2>
            {examples.map((ex) => (
              <button
                key={ex.id}
                className={`list-item ${selectedExample?.id === ex.id ? "active" : ""}`}
                onClick={() => handleSelectExample(ex)}
              >
                <div className="list-item-top">
                  <span>{ex.id}</span>
                  <CategoryPill category={ex.category} />
                </div>
                <div className="list-item-sub">
                  {ex.spec ? `${ex.spec.mesh?.element_type} · h=${ex.spec.mesh?.target_size}${ex.spec.units?.length}` : "spec"}
                  {!ex.stl_exists && " · missing STL"}
                </div>
              </button>
            ))}
          </div>

          <div className="sidebar-section">
            <h2>Recent Runs ({runs.length})</h2>
            {runs.length === 0 && (
              <div style={{ fontSize: 12, color: "var(--muted)" }}>No runs yet. Pick an example and click Run.</div>
            )}
            {runs.slice(0, 15).map((r) => (
              <button
                key={r.run_id}
                className={`list-item ${activeRun?.run_id === r.run_id ? "active" : ""}`}
                onClick={() => handleLoadRun(r)}
              >
                <div className="list-item-top">
                  <span>{r.case_name}</span>
                  <StatusPill status={r.status} />
                </div>
                <div className="list-item-sub">
                  {r.timestamp}
                  {r.element_count ? ` · ${r.element_count} elems` : ""}
                </div>
              </button>
            ))}
          </div>
        </aside>

        {/* Main Content Area */}
        <main className="main-pane">
          <div className="tabbar">
            <div className="tabs">
              <button className={`tab-btn ${activeTab === "inputs" ? "active" : ""}`} onClick={() => setActiveTab("inputs")}>
                Inputs &amp; Spec
              </button>
              <button className={`tab-btn ${activeTab === "results" ? "active" : ""}`} onClick={() => setActiveTab("results")}>
                Results &amp; Manifest
                {manifest && <StatusPill status={manifest.status} />}
              </button>
              <button className={`tab-btn ${activeTab === "heatmap" ? "active" : ""}`} onClick={() => setActiveTab("heatmap")}>
                Force Distribution Heatmap
                {heatmap && (
                  <span className="pill pill-info">
                    {heatmap.has_reactions ? "F + R" : "F_app"}
                  </span>
                )}
              </button>
            </div>
            {activeRun && (
              <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                Run: {activeRun.run_id}
              </span>
            )}
          </div>

          <div className="content-scroll">
            {/* Engine Control Bar */}
            <div className="run-bar">
              <button className="btn btn-primary" disabled={running} onClick={handleRunEngine}>
                {running ? "Running febprep + FEBio..." : "Run Pipeline"}
              </button>
              <button className="btn" disabled={running} onClick={handleValidateSpec}>
                Validate Spec &amp; Check Tiers
              </button>
              <label>
                <input type="checkbox" checked={runSmoke} onChange={(e) => setRunSmoke(e.target.checked)} />
                FEBio Smoke Run
              </label>
              <label>
                Steps:
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={smokeSteps}
                  disabled={!runSmoke}
                  onChange={(e) => setSmokeSteps(e.target.value)}
                  style={{ width: 48, background: "#080c14", color: "var(--text)", border: "1px solid var(--border)", borderRadius: 4, padding: "2px 6px" }}
                />
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={includeReactions}
                  disabled={!runSmoke}
                  onChange={(e) => setIncludeReactions(e.target.checked)}
                />
                Capture FEBio Reaction Forces
              </label>
              <label title="Restrict automated edits to numerical-tier fields only">
                <input type="checkbox" checked={numericalOnly} onChange={(e) => setNumericalOnly(e.target.checked)} />
                Enforce Numerical-Only Edits
              </label>
            </div>

            {runError && (
              <div className="banner-err">
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
                  <span className="pill pill-err">{runError.code}</span>
                  <strong>Stage: {runError.stage || "engine"}</strong>
                </div>
                <div className="mono" style={{ fontSize: 12 }}>{runError.message}</div>
              </div>
            )}

            {/* TAB 1: INPUTS & SPEC */}
            {activeTab === "inputs" && (
              <div>
                {specCheck && (
                  <div className={specCheck.valid ? "banner-ok" : "banner-err"}>
                    {specCheck.valid ? (
                      <div>
                        <strong>Spec schema valid.</strong>{" "}
                        {specCheck.tier_diff && (
                          <span>
                            {specCheck.tier_diff.changes.length === 0
                              ? "No changes vs. base example."
                              : specCheck.tier_diff.is_numerical_only
                              ? `Numerical-only edits (${specCheck.tier_diff.changes.length} field(s)) — safe for autonomous agent.`
                              : `Contains physics-tier edits — requires human approval!`}
                          </span>
                        )}
                      </div>
                    ) : (
                      <div>
                        <span className="pill pill-err">{specCheck.error_code}</span> {specCheck.message}
                      </div>
                    )}
                  </div>
                )}

                {parsedSpec && (
                  <div className="grid-2">
                    <div className="card">
                      <div className="card-header">
                        <h3>Units &amp; Geometry</h3>
                        <span className="pill pill-physics">physics</span>
                      </div>
                      <table className="data-table">
                        <tbody>
                          <tr><th>Units</th><td className="mono">{parsedSpec.units?.length} / {parsedSpec.units?.force} / {parsedSpec.units?.mass} / {parsedSpec.units?.time} (scale={parsedSpec.units?.stl_scale})</td></tr>
                          <tr><th>STL Path</th><td className="mono">{parsedSpec.geometry?.stl_path}</td></tr>
                          <tr><th>Repair Policy</th><td className="mono">{parsedSpec.geometry?.repair_policy} (max ΔV={parsedSpec.geometry?.max_volume_change_pct}%) <span className="pill pill-numerical">numerical</span></td></tr>
                          <tr><th>Mesh</th><td className="mono">{parsedSpec.mesh?.element_type}, target={parsedSpec.mesh?.target_size} {parsedSpec.units?.length}, seed={parsedSpec.mesh?.seed} <span className="pill pill-numerical">numerical</span></td></tr>
                        </tbody>
                      </table>
                    </div>

                    <div className="card">
                      <div className="card-header">
                        <h3>Materials, BCs &amp; Loads</h3>
                        <span className="pill pill-physics">physics</span>
                      </div>
                      <table className="data-table">
                        <tbody>
                          <tr>
                            <th>Materials</th>
                            <td className="mono">
                              {(parsedSpec.materials || []).map((m) => `${m.name} (${m.type})`).join(", ")}
                            </td>
                          </tr>
                          <tr>
                            <th>Fields</th>
                            <td className="mono">
                              {(parsedSpec.fields || []).length > 0
                                ? parsedSpec.fields.map((f) => `${f.name} [${f.resample_method}, ${f.units || "raw"}]`).join(", ")
                                : "None (constant parameters)"}
                            </td>
                          </tr>
                          <tr>
                            <th>BCs</th>
                            <td className="mono">
                              {(parsedSpec.boundary_conditions || []).map((b) => `${b.name} (${b.type}, ${b.selector?.type})`).join("; ") || "None"}
                            </td>
                          </tr>
                          <tr>
                            <th>Loads</th>
                            <td className="mono">
                              {(parsedSpec.loads || []).map((l) => `${l.name} (${l.type}, ${l.selector?.type})`).join("; ") || "None"}
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                <div className="card">
                  <div className="card-header">
                    <h3>Editable spec.yaml</h3>
                    <span style={{ fontSize: 12, color: "var(--muted)" }}>
                      Edit numerical or physics parameters, then click Validate or Run Pipeline
                    </span>
                  </div>
                  <textarea
                    className="yaml-editor"
                    spellCheck={false}
                    value={specYaml}
                    onChange={(e) => setSpecYaml(e.target.value)}
                  />
                </div>
              </div>
            )}

            {/* TAB 2: RESULTS & MANIFEST */}
            {activeTab === "results" && (
              <div>
                {!manifest ? (
                  <div className="card">
                    <h3>No Run Selected</h3>
                    <p style={{ color: "var(--muted)" }}>Click "Run Pipeline" or pick a run from the left sidebar.</p>
                  </div>
                ) : (
                  <>
                    {/* Pipeline Stage Strip */}
                    <div className="stage-strip">
                      <div className="stage-chip">
                        STL Check/Repair <StatusPill status={manifest.stl_repair?.after?.passed} />
                      </div>
                      <div className="stage-chip">
                        Mesh <StatusPill status={Boolean(manifest.mesh_summary)} />
                      </div>
                      <div className="stage-chip">
                        Quality Gate <StatusPill status={manifest.mesh_quality?.passed} />
                      </div>
                      <div className="stage-chip">
                        Validation <StatusPill status={manifest.validation?.passed} />
                      </div>
                      {manifest.smoke_run && (
                        <div className="stage-chip">
                          FEBio Smoke <StatusPill status={manifest.smoke_run.normal_termination} />
                        </div>
                      )}
                    </div>

                    {/* Key Metrics */}
                    <div className="grid-4" style={{ marginBottom: 14 }}>
                      <div className="stat-card">
                        <div className="stat-label">Mesh Size</div>
                        <div className="stat-value">
                          {manifest.mesh_summary ? `${manifest.mesh_summary.element_count}` : "—"}
                        </div>
                        <div className="stat-sub">
                          {manifest.mesh_summary
                            ? `${manifest.mesh_summary.element_type} · ${manifest.mesh_summary.node_count} nodes`
                            : "Not meshed"}
                        </div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Quality (AR / Min Dih)</div>
                        <div className="stat-value">
                          {manifest.mesh_quality
                            ? `${manifest.mesh_quality.aspect_ratio.max.toFixed(2)} / ${manifest.mesh_quality.min_dihedral_deg.min.toFixed(1)}°`
                            : "—"}
                        </div>
                        <div className="stat-sub">
                          {manifest.mesh_quality
                            ? `min scaled J = ${manifest.mesh_quality.scaled_jacobian.min.toFixed(3)}`
                            : "Not evaluated"}
                        </div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">RBM Constraint Rank</div>
                        <div className="stat-value">
                          {manifest.validation ? `${manifest.validation.rbm_rank} / 6` : "—"}
                        </div>
                        <div className="stat-sub">
                          {manifest.validation ? `${manifest.validation.constrained_dof_count} DOFs constrained` : "Not validated"}
                        </div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">FEBio 4.13 Smoke</div>
                        <div className="stat-value">
                          {manifest.smoke_run
                            ? manifest.smoke_run.normal_termination
                              ? `${manifest.smoke_run.elapsed_seconds}s`
                              : "FAILED"
                            : "Skipped"}
                        </div>
                        <div className="stat-sub">
                          {manifest.smoke_run ? `${manifest.smoke_run.steps_completed} step(s) converged` : "—"}
                        </div>
                      </div>
                    </div>

                    {/* Diagnostics */}
                    {manifest.diagnostics && manifest.diagnostics.length > 0 && (
                      <div className="card">
                        <h3>Diagnostics ({manifest.diagnostics.length})</h3>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Code</th>
                              <th>Severity</th>
                              <th>Stage</th>
                              <th>Message</th>
                            </tr>
                          </thead>
                          <tbody>
                            {manifest.diagnostics.map((d, idx) => (
                              <tr key={idx}>
                                <td>
                                  <span className={`pill ${d.severity === "error" ? "pill-err" : d.severity === "warning" ? "pill-warn" : "pill-info"}`}>
                                    {d.code}
                                  </span>
                                </td>
                                <td className="mono">{d.severity}</td>
                                <td className="mono">{d.stage}</td>
                                <td>{d.message}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {/* Field Resampling Summary */}
                    {manifest.field_reports && manifest.field_reports.length > 0 && (
                      <div className="card">
                        <h3>Field Resampling &amp; Coverage</h3>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Field</th>
                              <th>Source → Target</th>
                              <th>Method</th>
                              <th>Coverage</th>
                              <th>Median NN Dist</th>
                              <th>Resampled Range</th>
                            </tr>
                          </thead>
                          <tbody>
                            {manifest.field_reports.map((f, i) => (
                              <tr key={i}>
                                <td className="mono">{f.name}</td>
                                <td className="mono">{f.source_point_count} → {f.target_element_count}</td>
                                <td className="mono">{f.resample_method}</td>
                                <td><span className={`pill ${f.passed ? "pill-ok" : "pill-err"}`}>{(f.coverage * 100).toFixed(2)}%</span></td>
                                <td className="mono">{f.nn_distance_median.toFixed(3)}</td>
                                <td className="mono">
                                  {f.resampled_min.toFixed(1)} .. {f.resampled_max.toFixed(1)} {f.units || ""}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {/* Artifacts & Logs */}
                    <div className="grid-2">
                      <div className="card">
                        <h3>Run Artifacts &amp; SHA-256 Hashes</h3>
                        <div className="artifact-links" style={{ marginBottom: 10 }}>
                          {(activeRun.artifacts || []).map((fname) => (
                            <a
                              key={fname}
                              className="artifact-link"
                              href={`/api/runs/${encodeURIComponent(activeRun.case_name)}/${encodeURIComponent(activeRun.timestamp)}/artifacts/${encodeURIComponent(fname)}`}
                              target="_blank"
                              rel="noreferrer"
                            >
                              {fname}
                            </a>
                          ))}
                        </div>
                        <pre className="code-block">
                          {JSON.stringify(manifest.file_hashes_sha256, null, 2)}
                        </pre>
                      </div>

                      <div className="card">
                        <h3>FEBio Smoke Output Tail</h3>
                        <pre className="code-block">
                          {manifest.smoke_run?.stdout_tail || "No smoke run log available."}
                        </pre>
                      </div>
                    </div>
                  </>
                )}
              </div>
            )}

            {/* TAB 3: SEPARATE FORCE DISTRIBUTION HEATMAP */}
            {activeTab === "heatmap" && <window.ForceHeatmap heatmap={heatmap} />}
          </div>
        </main>
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
