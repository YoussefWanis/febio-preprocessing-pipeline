"""Build a single self-contained HTML explainer at docs/index.html (ready for GitHub Pages / sharing).

Inlines UI/styles.css, UI/explainer_assets/summary.json metrics, and all 6 PNG figures as base64
data URIs so the file opens directly in any browser without running Flask.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_DIR = REPO_ROOT / "UI"
ASSETS_DIR = UI_DIR / "explainer_assets"
OUT_HTML = REPO_ROOT / "docs" / "index.html"


def build_standalone_explainer() -> Path:
    html = (UI_DIR / "explainer.html").read_text(encoding="utf-8")
    css = (UI_DIR / "styles.css").read_text(encoding="utf-8")
    summary = json.loads((ASSETS_DIR / "summary.json").read_text(encoding="utf-8"))

    # 1. Inline styles.css
    html = html.replace(
        '<link rel="stylesheet" href="/ui/styles.css" />',
        f"<style>\n{css}\n  </style>",
    )

    # 2. Inline all 6 PNG figures as base64 data URIs
    def _embed_img(match: re.Match[str]) -> str:
        fname = match.group(1)
        img_path = ASSETS_DIR / fname
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{b64}"'

    html = re.sub(r'src="/ui/explainer_assets/([^"]+\.png)"', _embed_img, html)

    # 3. Replace live-workbench links with clear standalone banner badge
    html = html.replace(
        '<a href="/" class="btn btn-primary" style="text-decoration: none;">Open Interactive Workbench →</a>',
        '<span class="pill pill-ok">FEBio 4.13.0 Verified · Standalone Report</span>',
    )
    html = html.replace(
        '      <div style="margin-top: 20px; text-align: center;">\n'
        '        <a href="/" class="btn btn-primary" style="text-decoration: none; padding: 10px 20px; font-size: 14px;">\n'
        '          Launch Live febprep Workbench &amp; Interactive Heatmap →\n'
        '        </a>\n'
        '      </div>',
        '      <div style="margin-top: 20px; text-align: center; color: var(--muted); font-size: 13px;">\n'
        '        Run locally with <code>.\\.venv\\Scripts\\python.exe -m api.app</code> to launch the live interactive Workbench &amp; 3D Force Heatmap.\n'
        '      </div>',
    )

    # 4. Inline summary.json directly so no fetch() is needed when opened from file:// or GitHub Pages
    summary_js = json.dumps(summary)
    html = re.sub(
        r'fetch\("/ui/explainer_assets/summary\.json"\)\s*\.then\(\(r\) => \(r\.ok \? r\.json\(\) : null\)\)\s*\.then\(\(s\) => \{',
        f"Promise.resolve({summary_js}).then((s) => {{",
        html,
        flags=re.MULTILINE,
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    return OUT_HTML


if __name__ == "__main__":
    out = build_standalone_explainer()
    print(f"Built standalone explainer: {out} ({out.stat().st_size / (1024*1024):.2f} MiB)")
