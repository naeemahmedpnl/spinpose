"""Generate HTML demo reports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Optional

from jinja2 import Template

from analysis.metrics_2d import MetricResult
from capture.quality_gate import QualityReport
from config import OUTPUT_DIR

REPORT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>SpinePose Demo Report</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2rem; background: #f5f7fa; }
    h1 { color: #1a1a2e; }
    .card { background: white; border-radius: 12px; padding: 1.5rem; margin-bottom: 1rem; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
    table { width: 100%; border-collapse: collapse; }
    th, td { text-align: left; padding: 0.6rem; border-bottom: 1px solid #eee; }
    .normal { color: #059669; font-weight: 600; }
    .mild { color: #d97706; font-weight: 600; }
    .moderate { color: #dc2626; font-weight: 600; }
    .unavailable { color: #6b7280; font-style: italic; }
    img { max-width: 100%; border-radius: 8px; }
    .meta { color: #6b7280; font-size: 0.9rem; }
  </style>
</head>
<body>
  <h1>SpinePose Client Demo Report</h1>
  <p class="meta">Generated: {{ timestamp }} | Backend: {{ backend }} | View: {{ view }}</p>

  <div class="card">
    <h2>Quality Check</h2>
    <p>{{ quality_summary }}</p>
    <ul>{% for msg in quality_messages %}<li>{{ msg }}</li>{% endfor %}</ul>
  </div>

  {% if image_path %}
  <div class="card">
    <h2>Visualization</h2>
    <img src="{{ image_path }}" alt="Pose overlay">
  </div>
  {% endif %}

  <div class="card">
    <h2>2D Metrics (RGB)</h2>
    <table>
      <tr><th>Metric</th><th>Value</th><th>Status</th><th>Notes</th></tr>
      {% for m in metrics_2d %}
      <tr>
        <td>{{ m.name }}</td>
        <td>{% if m.available %}{{ m.value }} {{ m.unit }}{% else %}—{% endif %}</td>
        <td class="{{ m.status }}">{{ m.status }}</td>
        <td>{{ m.description }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>

  <div class="card">
    <h2>3D Metrics (Depth Required)</h2>
    <table>
      <tr><th>Metric</th><th>Value</th><th>Status</th><th>Notes</th></tr>
      {% for m in metrics_3d %}
      <tr>
        <td>{{ m.name }}</td>
        <td>{% if m.available %}{{ m.value }} {{ m.unit }}{% else %}—{% endif %}</td>
        <td class="{{ m.status }}">{{ m.status }}</td>
        <td>{{ m.description }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>
</body>
</html>
"""


class ReportGenerator:
    def __init__(self, output_dir: Path = OUTPUT_DIR) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_html(
        self,
        metrics_2d: List[MetricResult],
        metrics_3d: List[MetricResult],
        quality: QualityReport,
        backend: str,
        view: str = "front",
        image_path: Optional[str] = None,
    ) -> Path:
        template = Template(REPORT_TEMPLATE)
        html = template.render(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            backend=backend,
            view=view,
            quality_summary=quality.summary(),
            quality_messages=quality.messages,
            metrics_2d=[m.to_dict() for m in metrics_2d],
            metrics_3d=[m.to_dict() for m in metrics_3d],
            image_path=image_path,
        )
        out_path = self.output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        out_path.write_text(html, encoding="utf-8")
        return out_path
