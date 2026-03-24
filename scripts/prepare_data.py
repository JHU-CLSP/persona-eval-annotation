"""
prepare_data.py — Generate POTATO-ready JSONL from raw summaries.

Input JSON format (data/sample_summaries.json):
  [
    {
      "id": "doc001",
      "source": "Optional source text shown to annotator...",
      "summaries": ["text A", "text B", "text C", "text D"]
    },
    ...
  ]

Output JSONL format (data/summaries.jsonl):
  One JSON object per line, with an "id" field and a "text" field
  containing the ranking HTML layout for POTATO.

Usage:
  python scripts/prepare_data.py
  python scripts/prepare_data.py data/my_summaries.json data/output.jsonl
"""

import json
import html
import sys
import os

# ── HTML template ─────────────────────────────────────────────────────────────
# Uses Python str.format() — double-braces {{ }} are literal braces in the output.

DOCUMENT_TEMPLATE = """\
<style>
.t-wrap {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  max-width: 960px;
  padding: 10px 0 20px;
  color: #333;
}}
.t-source {{
  background: #f8f9fa;
  border-left: 4px solid #bbb;
  padding: 10px 16px;
  margin-bottom: 22px;
  border-radius: 0 4px 4px 0;
}}
.t-source h4 {{
  margin: 0 0 6px 0;
  font-size: 0.78em;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #888;
}}
.t-source p {{
  margin: 0;
  font-size: 0.93em;
  line-height: 1.6;
  color: #555;
  max-height: 140px;
  overflow-y: auto;
}}
.t-step-indicator {{
  display: flex;
  gap: 8px;
  align-items: center;
  margin-bottom: 14px;
  font-size: 0.82em;
  color: #888;
}}
.t-step {{
  padding: 3px 10px;
  border-radius: 12px;
  border: 1px solid #ddd;
  background: #f5f5f5;
}}
.t-step.active {{
  background: #1976D2;
  color: #fff;
  border-color: #1976D2;
  font-weight: 600;
}}
.t-step.done {{
  background: #e8f4fd;
  color: #1976D2;
  border-color: #90caf9;
}}
.t-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-bottom: 18px;
}}
.t-card {{
  padding: 12px 14px;
  border: 2px solid #e0e0e0;
  border-radius: 6px;
  background: #fff;
  position: relative;
  transition: border-color 0.2s, background-color 0.2s;
}}
.t-card-header {{
  display: flex;
  align-items: center;
  margin-bottom: 8px;
}}
.t-card-label {{
  font-weight: 700;
  font-size: 0.75em;
  color: #888;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}}
.t-card-text {{
  font-size: 0.93em;
  line-height: 1.6;
  color: #333;
}}
.t-hint {{
  margin-top: 4px;
  padding: 9px 14px;
  background: #fff8e1;
  border-left: 3px solid #ffc107;
  border-radius: 0 4px 4px 0;
  font-size: 0.88em;
  color: #795548;
}}
</style>

<div class="t-wrap">
  {source_section}

  <!-- Hidden data store for all 4 summaries -->
  <div id="t-data-A" style="display:none">{summary_a}</div>
  <div id="t-data-B" style="display:none">{summary_b}</div>
  <div id="t-data-C" style="display:none">{summary_c}</div>
  <div id="t-data-D" style="display:none">{summary_d}</div>

  <div class="t-step-indicator">
    <span class="t-step active" id="t-step-1">1: A vs B</span>
    <span style="color:#ccc">&#8250;</span>
    <span class="t-step" id="t-step-2">2: C vs D</span>
    <span style="color:#ccc">&#8250;</span>
    <span class="t-step" id="t-step-3">3: Final</span>
  </div>

  <div class="t-grid">
    <div class="t-card">
      <div class="t-card-header">
        <span class="t-card-label" id="t-label-left">Summary A</span>
      </div>
      <div class="t-card-text" id="t-text-left">{summary_a}</div>
    </div>
    <div class="t-card">
      <div class="t-card-header">
        <span class="t-card-label" id="t-label-right">Summary B</span>
      </div>
      <div class="t-card-text" id="t-text-right">{summary_b}</div>
    </div>
  </div>

  <div class="t-hint">
    &#8595; Compare the two summaries above, then choose your preference below &#8595;
  </div>
</div>

<script>
(function () {{
  function getSelected(name) {{
    var el = document.querySelector("input[name='" + name + "']:checked");
    return el ? el.value : null;
  }}

  function showPair(left, right) {{
    var lData = document.getElementById("t-data-" + left);
    var rData = document.getElementById("t-data-" + right);
    if (!lData || !rData) return;
    document.getElementById("t-label-left").textContent = "Summary " + left;
    document.getElementById("t-label-right").textContent = "Summary " + right;
    document.getElementById("t-text-left").innerHTML = lData.innerHTML;
    document.getElementById("t-text-right").innerHTML = rData.innerHTML;
  }}

  function setStep(n) {{
    [1, 2, 3].forEach(function (i) {{
      var el = document.getElementById("t-step-" + i);
      if (!el) return;
      el.classList.remove("active", "done");
      if (i < n) el.classList.add("done");
      else if (i === n) el.classList.add("active");
    }});
  }}

  // Show only the POTATO form(s) relevant to the current step.
  // round_1_a and round_1_b are plain <form> elements; round_2 variants
  // are wrapped in a .display-logic-container managed by POTATO.
  function setActiveForm(visibleId) {{
    var all = ["round_1_a", "round_1_b"];
    all.forEach(function (id) {{
      var el = document.getElementById(id);
      if (el) el.style.display = id === visibleId ? "" : "none";
    }});
    // Round_2 containers: let POTATO display-logic handle visibility,
    // but hide them entirely until step 3.
    var r2 = document.querySelectorAll(".display-logic-container");
    r2.forEach(function (el) {{
      el.style.display = visibleId === "round_2" ? "" : "none";
    }});
  }}

  function updateView() {{
    var r1a = getSelected("round_1_a");
    var r1b = getSelected("round_1_b");

    if (!r1a) {{
      showPair("A", "B");
      setStep(1);
      setActiveForm("round_1_a");
    }} else if (!r1b) {{
      showPair("C", "D");
      setStep(2);
      setActiveForm("round_1_b");
    }} else {{
      showPair(r1a, r1b);
      setStep(3);
      setActiveForm("round_2");
    }}
  }}

  document.addEventListener("change", function (e) {{
    if (e.target && e.target.type === "radio") updateView();
  }});

  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", updateView);
  }} else {{
    updateView();
  }}
}})();
</script>
"""

SOURCE_SECTION_TEMPLATE = """\
  <div class="t-source">
    <h4>Source text</h4>
    <p>{source_text}</p>
  </div>
"""


# ── Core functions ────────────────────────────────────────────────────────────

def make_document_html(summary_a: str, summary_b: str,
                       summary_c: str, summary_d: str,
                       source: str | None = None) -> str:
    source_section = ""
    if source and source.strip():
        source_section = SOURCE_SECTION_TEMPLATE.format(
            source_text=html.escape(source)
        )
    return DOCUMENT_TEMPLATE.format(
        source_section=source_section,
        summary_a=html.escape(summary_a),
        summary_b=html.escape(summary_b),
        summary_c=html.escape(summary_c),
        summary_d=html.escape(summary_d),
    )


def prepare_data(input_path: str, output_path: str) -> None:
    with open(input_path, encoding="utf-8") as f:
        records = json.load(f)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    written = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for rec in records:
            summaries = rec.get("summaries", [])
            if len(summaries) < 4:
                print(f"  [skip] {rec.get('id')} — need 4 summaries, got {len(summaries)}")
                continue

            document_html = make_document_html(
                summary_a=summaries[0],
                summary_b=summaries[1],
                summary_c=summaries[2],
                summary_d=summaries[3],
                source=rec.get("source"),
            )

            out.write(json.dumps({
                "id":        rec["id"],
                "text":      document_html,
                "summary_a": summaries[0],
                "summary_b": summaries[1],
                "summary_c": summaries[2],
                "summary_d": summaries[3],
                "source":    rec.get("source", ""),
            }, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {written} items to {output_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    input_path  = sys.argv[1] if len(sys.argv) > 1 else "data/sample_summaries.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "data/summaries.jsonl"
    prepare_data(input_path, output_path)
