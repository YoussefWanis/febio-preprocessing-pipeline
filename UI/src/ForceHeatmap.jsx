/* Dedicated Force Distribution Heatmap component (2D projection heatmap + 3D rotatable force view). */

const PLASMA_STOPS = [
  [0.0, [13, 8, 135]],
  [0.2, [106, 0, 168]],
  [0.4, [177, 42, 144]],
  [0.6, [225, 100, 98]],
  [0.8, [252, 166, 54]],
  [1.0, [240, 249, 33]],
];

function plasmaColor(t, alpha = 1.0) {
  const c = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  for (let i = 0; i < PLASMA_STOPS.length - 1; i++) {
    const [t0, c0] = PLASMA_STOPS[i];
    const [t1, c1] = PLASMA_STOPS[i + 1];
    if (c >= t0 && c <= t1) {
      const f = (c - t0) / (t1 - t0);
      const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
  }
  return `rgba(240, 249, 33, ${alpha})`;
}

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (Math.abs(v) !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) {
    return v.toExponential(2);
  }
  return Number(v).toFixed(digits);
}

function ForceHeatmap({ heatmap }) {
  const { useState, useEffect, useRef, useMemo } = React;

  const [layer, setLayer] = useState("combined");
  const [plane, setPlane] = useState("xz");
  const [showVectors, setShowVectors] = useState(true);
  const [showBCs, setShowBCs] = useState(true);
  const [hoverInfo, setHoverInfo] = useState(null);

  // 3D rotation state (yaw, pitch, zoom)
  const [rot, setRot] = useState({ yaw: 0.65, pitch: 0.42, zoom: 1.0 });
  const dragRef = useRef({ active: false, x: 0, y: 0 });
  const canvas2dRef = useRef(null);
  const canvas3dRef = useRef(null);

  // Pick a sensible default layer when heatmap changes
  useEffect(() => {
    if (!heatmap) return;
    if (heatmap.has_reactions && heatmap.summary.total_applied_magnitude > 0) {
      setLayer("combined");
    } else if (heatmap.has_reactions) {
      setLayer("reaction");
    } else if (heatmap.summary.total_applied_magnitude > 0) {
      setLayer("applied");
    } else if (heatmap.grids && heatmap.grids.modulus) {
      setLayer("modulus");
    } else {
      setLayer("applied");
    }
  }, [heatmap]);

  const activeUnit = useMemo(() => {
    if (!heatmap) return "N";
    return layer === "modulus" ? (heatmap.units?.stress || "MPa") : (heatmap.units?.force || "N");
  }, [heatmap, layer]);

  const activeGrid = useMemo(() => {
    if (!heatmap || !heatmap.grids) return null;
    const byLayer = heatmap.grids[layer];
    return byLayer ? byLayer[plane] : null;
  }, [heatmap, layer, plane]);

  const activeRange = useMemo(() => {
    if (!heatmap) return { min: 0, max: 0 };
    if (layer === "modulus" && heatmap.modulus_stats) {
      return { min: heatmap.modulus_stats.min, max: heatmap.modulus_stats.max };
    }
    if (layer === "applied") {
      return { min: 0, max: heatmap.summary?.max_nodal_applied_force || 0 };
    }
    if (layer === "reaction") {
      return { min: 0, max: heatmap.summary?.max_nodal_reaction_force || 0 };
    }
    // combined
    const maxC = activeGrid ? activeGrid.max_val : 0;
    return { min: 0, max: maxC };
  }, [heatmap, layer, activeGrid]);

  // Draw 2D Spatial Heatmap Canvas
  useEffect(() => {
    const canvas = canvas2dRef.current;
    if (!canvas || !heatmap || !activeGrid) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pad = 42;

    ctx.fillStyle = "#070b12";
    ctx.fillRect(0, 0, W, H);

    const { bins, u_min, u_max, v_min, v_max, cells } = activeGrid;
    const du = Math.max(u_max - u_min, 1e-9);
    const dv = Math.max(v_max - v_min, 1e-9);

    // Maintain true geometric aspect ratio inside plot box
    const plotW = W - 2 * pad;
    const plotH = H - 2 * pad;
    const scale = Math.min(plotW / du, plotH / dv);
    const drawW = du * scale;
    const drawH = dv * scale;
    const ox = pad + (plotW - drawW) / 2;
    const oy = pad + (plotH - drawH) / 2;

    const toPxU = (u) => ox + (u - u_min) * scale;
    const toPxV = (v) => oy + drawH - (v - v_min) * scale;

    // Subtle background grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const gx = ox + (drawW * g) / 4;
      const gy = oy + (drawH * g) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, oy);
      ctx.lineTo(gx, oy + drawH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ox, gy);
      ctx.lineTo(ox + drawW, gy);
      ctx.stroke();
    }

    const cellW = Math.max(drawW / bins, 2.5);
    const cellH = Math.max(drawH / bins, 2.5);
    const vmin = activeRange.min;
    const vmax = activeRange.max;
    const denom = Math.max(vmax - vmin, 1e-12);

    // Draw mesh silhouette first (zero-value occupied cells)
    ctx.fillStyle = "rgba(51, 65, 85, 0.45)";
    for (const [cu, rv, val] of cells) {
      if (val <= 0 && layer !== "modulus") {
        const px = ox + (cu / bins) * drawW;
        const py = oy + drawH - ((rv + 1) / bins) * drawH;
        ctx.fillRect(px, py, cellW + 0.8, cellH + 0.8);
      }
    }

    // Draw heated cells (sorted low -> high so peaks stay visible)
    const hotCells = cells
      .filter((c) => (layer === "modulus" ? true : c[2] > 0))
      .sort((a, b) => a[2] - b[2]);

    for (const [cu, rv, val] of hotCells) {
      const t = (val - vmin) / denom;
      const px = ox + (cu / bins) * drawW;
      const py = oy + drawH - ((rv + 1) / bins) * drawH;
      ctx.fillStyle = plasmaColor(t, 0.94);
      ctx.fillRect(px - 0.5, py - 0.5, cellW + 1.5, cellH + 1.5);
    }

    const axisIdx = plane === "xy" ? [0, 1] : plane === "xz" ? [0, 2] : [1, 2];
    const axisLabels = plane === "xy" ? ["X", "Y"] : plane === "xz" ? ["X", "Z"] : ["Y", "Z"];

    // Optional BC markers
    if (showBCs && layer !== "modulus" && heatmap.nodes) {
      for (const n of heatmap.nodes) {
        if (n.bc === 0) continue;
        const pu = toPxU(n[axisLabels[0].toLowerCase()]);
        const pv = toPxV(n[axisLabels[1].toLowerCase()]);
        ctx.beginPath();
        ctx.arc(pu, pv, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = n.bc === 2 ? "#c4b5fd" : "#38bdf8";
        ctx.fill();
      }
    }

    // Optional directional force vector arrows
    if (showVectors && layer !== "modulus" && heatmap.nodes) {
      const vecNodes = heatmap.nodes.filter((n) => {
        if (layer === "applied") return n.fa_mag > 0;
        if (layer === "reaction") return n.fr_mag > 1e-12;
        return n.fa_mag > 0 || n.fr_mag > 1e-12;
      });
      const step = Math.max(1, Math.floor(vecNodes.length / 120));
      const maxArrowLen = 28;

      for (let i = 0; i < vecNodes.length; i += step) {
        const n = vecNodes[i];
        const vec =
          layer === "reaction"
            ? n.fr
            : layer === "applied"
            ? n.fa
            : n.fa_mag >= n.fr_mag
            ? n.fa
            : n.fr;
        const mag = Math.hypot(vec[0], vec[1], vec[2]);
        if (mag <= 1e-12) continue;

        const isReaction = layer === "reaction" || (layer === "combined" && n.fr_mag > n.fa_mag);
        const duv = [vec[axisIdx[0]], vec[axisIdx[1]]];
        const norm2d = Math.hypot(duv[0], duv[1]);
        if (norm2d <= 1e-12) continue;

        const len = Math.max(8, Math.min(maxArrowLen, (mag / Math.max(vmax, 1e-12)) * maxArrowLen));
        const dx = (duv[0] / norm2d) * len;
        const dy = -(duv[1] / norm2d) * len; // canvas Y points down

        const x0 = toPxU(n[axisLabels[0].toLowerCase()]);
        const y0 = toPxV(n[axisLabels[1].toLowerCase()]);
        const x1 = x0 + dx;
        const y1 = y0 + dy;

        ctx.strokeStyle = isReaction ? "rgba(56, 189, 248, 0.9)" : "rgba(254, 240, 138, 0.95)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();

        // Arrowhead
        const ang = Math.atan2(y1 - y0, x1 - x0);
        const head = 5;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x1 - head * Math.cos(ang - 0.5), y1 - head * Math.sin(ang - 0.5));
        ctx.lineTo(x1 - head * Math.cos(ang + 0.5), y1 - head * Math.sin(ang + 0.5));
        ctx.closePath();
        ctx.fillStyle = isReaction ? "#38bdf8" : "#fef08a";
        ctx.fill();
      }
    }

    // Axes border & labels
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy, drawW, drawH);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";
    const uUnit = heatmap.units?.length || "mm";
    ctx.fillText(`${axisLabels[0]} [${fmtNum(u_min, 1)} .. ${fmtNum(u_max, 1)} ${uUnit}]`, ox, oy + drawH + 22);
    ctx.save();
    ctx.translate(15, oy + drawH);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${axisLabels[1]} [${fmtNum(v_min, 1)} .. ${fmtNum(v_max, 1)} ${uUnit}]`, 0, 0);
    ctx.restore();
  }, [heatmap, activeGrid, layer, plane, showVectors, showBCs, activeRange]);

  // Draw 3D Rotatable Force Heatmap Canvas
  useEffect(() => {
    const canvas = canvas3dRef.current;
    if (!canvas || !heatmap) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;

    ctx.fillStyle = "#070b12";
    ctx.fillRect(0, 0, W, H);

    const bmin = heatmap.bbox?.min || [0, 0, 0];
    const bmax = heatmap.bbox?.max || [1, 1, 1];
    const cx = 0.5 * (bmin[0] + bmax[0]);
    const cy = 0.5 * (bmin[1] + bmax[1]);
    const cz = 0.5 * (bmin[2] + bmax[2]);
    const span = Math.max(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2], 1e-6);
    const scale = (Math.min(W, H) * 0.72 * rot.zoom) / span;

    const cyaw = Math.cos(rot.yaw), syaw = Math.sin(rot.yaw);
    const cpitch = Math.cos(rot.pitch), spitch = Math.sin(rot.pitch);

    const project = (x, y, z) => {
      const dx = x - cx, dy = y - cy, dz = z - cz;
      // Rotate around Z (yaw), then X (pitch)
      const x1 = dx * cyaw - dy * syaw;
      const y1 = dx * syaw + dy * cyaw;
      const z1 = dz;
      const y2 = y1 * cpitch - z1 * spitch;
      const z2 = y1 * spitch + z1 * cpitch;
      return { px: W * 0.5 + x1 * scale, py: H * 0.5 - z2 * scale, depth: y2 };
    };

    const vmin = activeRange.min;
    const vmax = activeRange.max;
    const denom = Math.max(vmax - vmin, 1e-12);

    const pts = [];
    if (layer === "modulus" && heatmap.modulus_points && heatmap.modulus_points.length > 0) {
      for (const p of heatmap.modulus_points) {
        const pr = project(p.x, p.y, p.z);
        pts.push({ ...pr, val: p.v, hot: true });
      }
    } else if (heatmap.nodes) {
      for (const n of heatmap.nodes) {
        const val =
          layer === "applied"
            ? n.fa_mag
            : layer === "reaction"
            ? n.fr_mag
            : n.fa_mag + n.fr_mag;
        const pr = project(n.x, n.y, n.z);
        pts.push({ ...pr, val, bc: n.bc, hot: val > 1e-12 });
      }
    }

    // Painter's sort back-to-front, with hot force nodes biased slightly forward for clarity
    pts.sort((a, b) => (a.hot !== b.hot ? (a.hot ? 1 : -1) : a.depth - b.depth));

    for (const p of pts) {
      if (!p.hot && layer !== "modulus") {
        ctx.fillStyle = p.bc > 0 && showBCs ? "rgba(56, 189, 248, 0.55)" : "rgba(100, 116, 139, 0.28)";
        ctx.fillRect(p.px - 1.2, p.py - 1.2, 2.4, 2.4);
      } else {
        const t = (p.val - vmin) / denom;
        const r = layer === "modulus" ? 2.6 : 2.5 + 3.8 * t;
        ctx.beginPath();
        ctx.arc(p.px, p.py, r, 0, Math.PI * 2);
        ctx.fillStyle = plasmaColor(t, 0.92);
        ctx.fill();
      }
    }

    // Draw small XYZ orientation triad in bottom-left
    const ox = 44, oy = H - 38;
    const axes = [
      { v: [1, 0, 0], c: "#f87171", l: "X" },
      { v: [0, 1, 0], c: "#4ade80", l: "Y" },
      { v: [0, 0, 1], c: "#60a5fa", l: "Z" },
    ];
    for (const a of axes) {
      const [dx, dy, dz] = a.v;
      const x1 = dx * cyaw - dy * syaw;
      const y1 = dx * syaw + dy * cyaw;
      const z2 = y1 * spitch + dz * cpitch;
      ctx.strokeStyle = a.c;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ox + x1 * 22, oy - z2 * 22);
      ctx.stroke();
      ctx.fillStyle = a.c;
      ctx.font = "10px Consolas, monospace";
      ctx.fillText(a.l, ox + x1 * 28 - 3, oy - z2 * 28 + 3);
    }

    ctx.fillStyle = "#64748b";
    ctx.font = "11px Consolas, monospace";
    ctx.fillText("Drag to rotate  |  Scroll to zoom", 12, 18);
  }, [heatmap, layer, rot, showBCs, activeRange]);

  const handle2DHover = (e) => {
    const canvas = canvas2dRef.current;
    if (!canvas || !heatmap || !activeGrid || !heatmap.nodes) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const pad = 42;
    const { u_min, u_max, v_min, v_max } = activeGrid;
    const du = Math.max(u_max - u_min, 1e-9);
    const dv = Math.max(v_max - v_min, 1e-9);
    const plotW = canvas.width - 2 * pad;
    const plotH = canvas.height - 2 * pad;
    const scale = Math.min(plotW / du, plotH / dv);
    const drawW = du * scale;
    const drawH = dv * scale;
    const ox = pad + (plotW - drawW) / 2;
    const oy = pad + (plotH - drawH) / 2;

    const uVal = u_min + (mx - ox) / scale;
    const vVal = v_min + (oy + drawH - my) / scale;
    const axU = plane === "xy" || plane === "xz" ? "x" : "y";
    const axV = plane === "xy" ? "y" : "z";

    let best = null;
    let bestD2 = Infinity;
    for (const n of heatmap.nodes) {
      const d2 = (n[axU] - uVal) ** 2 + (n[axV] - vVal) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = n;
      }
    }
    if (best) setHoverInfo(best);
  };

  const exportPng = () => {
    const canvas = canvas2dRef.current;
    if (!canvas || !heatmap) return;
    const link = document.createElement("a");
    link.download = `${heatmap.case_name}_${layer}_${plane}_heatmap.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  if (!heatmap) {
    return (
      <div className="card">
        <h3>Force Distribution Heatmap</h3>
        <p style={{ color: "var(--muted)" }}>
          No force heatmap available for this run (run a valid case or one that reaches XML generation).
        </p>
      </div>
    );
  }

  const s = heatmap.summary || {};
  const fUnit = heatmap.units?.force || "N";
  const lUnit = heatmap.units?.length || "mm";

  return (
    <div>
      {/* Summary metrics */}
      <div className="grid-4" style={{ marginBottom: 14 }}>
        <div className="stat-card">
          <div className="stat-label">Total Applied Force</div>
          <div className="stat-value">
            {fmtNum(s.total_applied_magnitude, 2)} {fUnit}
          </div>
          <div className="stat-sub">
            [{s.total_applied_force?.map((x) => fmtNum(x, 1)).join(", ")}]
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">FEBio Reaction Force</div>
          <div className="stat-value">
            {heatmap.has_reactions ? `${fmtNum(s.total_reaction_magnitude, 2)} ${fUnit}` : "Not run"}
          </div>
          <div className="stat-sub">
            {heatmap.has_reactions
              ? `[${s.total_reaction_force?.map((x) => fmtNum(x, 1)).join(", ")}]`
              : "Enable smoke + reactions"}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Max Nodal Force</div>
          <div className="stat-value">
            {fmtNum(Math.max(s.max_nodal_applied_force || 0, s.max_nodal_reaction_force || 0), 3)} {fUnit}
          </div>
          <div className="stat-sub">
            {s.loaded_nodes} loaded / {s.constrained_nodes} BC nodes
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Static Equilibrium Check</div>
          <div className="stat-value">
            {heatmap.has_reactions ? `${fmtNum(s.force_balance_residual, 3)} ${fUnit}` : "—"}
          </div>
          <div className="stat-sub">
            {heatmap.has_reactions
              ? `|ΣF + ΣR| at t=${heatmap.eval_time}, max |u|=${fmtNum(s.max_displacement, 4)} ${lUnit}`
              : `Evaluated at t=${heatmap.eval_time}`}
          </div>
        </div>
      </div>

      {/* Controls */}
      <div className="card">
        <div className="card-header">
          <h3>Separate Force Distribution Heatmap ({heatmap.case_name})</h3>
          <button className="btn" onClick={exportPng}>
            Export 2D Heatmap PNG
          </button>
        </div>

        <div className="heatmap-controls">
          <div className="seg-group">
            <button className={`seg-btn ${layer === "applied" ? "active" : ""}`} onClick={() => setLayer("applied")}>
              Applied Loads
            </button>
            <button
              className={`seg-btn ${layer === "reaction" ? "active" : ""}`}
              disabled={!heatmap.has_reactions}
              onClick={() => setLayer("reaction")}
            >
              FEBio Reactions
            </button>
            <button className={`seg-btn ${layer === "combined" ? "active" : ""}`} onClick={() => setLayer("combined")}>
              Combined (F + R)
            </button>
            {heatmap.grids?.modulus && (
              <button className={`seg-btn ${layer === "modulus" ? "active" : ""}`} onClick={() => setLayer("modulus")}>
                Mapped E ({heatmap.units?.stress || "MPa"})
              </button>
            )}
          </div>

          <div className="seg-group">
            {["xy", "xz", "yz"].map((pl) => (
              <button key={pl} className={`seg-btn ${plane === pl ? "active" : ""}`} onClick={() => setPlane(pl)}>
                {pl.toUpperCase()} Plane
              </button>
            ))}
          </div>

          <label style={{ fontSize: 12, display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={showVectors} onChange={(e) => setShowVectors(e.target.checked)} />
            Force Vectors
          </label>
          <label style={{ fontSize: 12, display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={showBCs} onChange={(e) => setShowBCs(e.target.checked)} />
            BC Nodes
          </label>
        </div>

        <div className="grid-2">
          <div>
            <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 6 }}>
              2D Spatial Heatmap ({plane.toUpperCase()} projection — hover to inspect node forces)
            </div>
            <div className="canvas-wrap">
              <canvas
                ref={canvas2dRef}
                width={520}
                height={420}
                onMouseMove={handle2DHover}
                onMouseLeave={() => setHoverInfo(null)}
              />
            </div>
          </div>

          <div>
            <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 6 }}>
              3D Interactive Force Distribution (drag to orbit, scroll to zoom)
            </div>
            <div
              className="canvas-wrap"
              style={{ cursor: "grab" }}
              onMouseDown={(e) => {
                dragRef.current = { active: true, x: e.clientX, y: e.clientY };
              }}
              onMouseMove={(e) => {
                if (!dragRef.current.active) return;
                const dx = e.clientX - dragRef.current.x;
                const dy = e.clientY - dragRef.current.y;
                dragRef.current.x = e.clientX;
                dragRef.current.y = e.clientY;
                setRot((r) => ({ ...r, yaw: r.yaw + dx * 0.01, pitch: Math.max(-1.5, Math.min(1.5, r.pitch + dy * 0.01)) }));
              }}
              onMouseUp={() => {
                dragRef.current.active = false;
              }}
              onMouseLeave={() => {
                dragRef.current.active = false;
              }}
              onWheel={(e) => {
                e.preventDefault();
                setRot((r) => ({ ...r, zoom: Math.max(0.4, Math.min(3.0, r.zoom * (e.deltaY > 0 ? 0.92 : 1.08))) }));
              }}
            >
              <canvas ref={canvas3dRef} width={520} height={420} />
            </div>
          </div>
        </div>

        <div className="colorbar-row">
          <span>{fmtNum(activeRange.min, 3)} {activeUnit}</span>
          <div className="colorbar-gradient" />
          <span>{fmtNum(activeRange.max, 3)} {activeUnit}</span>
        </div>

        <div className="hover-box">
          {hoverInfo ? (
            <>
              <strong>Node #{hoverInfo.id}</strong> ({hoverInfo.x}, {hoverInfo.y}, {hoverInfo.z}) {lUnit} &nbsp;|&nbsp;
              F_app = [{hoverInfo.fa.map((v) => fmtNum(v, 3)).join(", ")}] (|{fmtNum(hoverInfo.fa_mag, 3)}| {fUnit})
              {heatmap.has_reactions && (
                <>
                  &nbsp;|&nbsp; R = [{hoverInfo.fr.map((v) => fmtNum(v, 3)).join(", ")}] (|{fmtNum(hoverInfo.fr_mag, 3)}| {fUnit})
                  &nbsp;|&nbsp; |u| = {fmtNum(hoverInfo.u_mag, 5)} {lUnit}
                </>
              )}
            </>
          ) : (
            <span style={{ color: "var(--muted)" }}>
              Hover over the 2D heatmap to inspect per-node coordinates, applied equivalent forces, and FEBio reactions.
              Yellow arrows = applied loads; cyan arrows/dots = reaction forces &amp; fixed BCs.
            </span>
          )}
        </div>
      </div>

      {/* Per-load breakdown table */}
      {heatmap.loads && heatmap.loads.length > 0 && (
        <div className="card">
          <h3>Applied Load Summary</h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>Load Name</th>
                <th>Type</th>
                <th>Target Set / Surface</th>
                <th>Count / Area</th>
                <th>Resultant Force ({fUnit})</th>
                <th>Magnitude ({fUnit})</th>
              </tr>
            </thead>
            <tbody>
              {heatmap.loads.map((ld, idx) => (
                <tr key={idx}>
                  <td className="mono">{ld.name}</td>
                  <td><span className="pill pill-info">{ld.type}</span></td>
                  <td className="mono">{ld.target}</td>
                  <td className="mono">
                    {ld.face_count ? `${ld.face_count} faces (${fmtNum(ld.total_area, 2)} ${lUnit}²)` : `${ld.node_count} nodes`}
                  </td>
                  <td className="mono">[{ld.resultant_force.map((x) => fmtNum(x, 2)).join(", ")}]</td>
                  <td className="mono"><strong>{fmtNum(ld.resultant_magnitude, 3)}</strong></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

window.ForceHeatmap = ForceHeatmap;
