// pytruth — minimal frontend logic

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// --- Tabs ----------------------------------------------------------------
$$(".tab").forEach((tab) => {
  tab.addEventListener("click", (e) => {
    e.preventDefault();
    $$(".tab").forEach((t) => t.classList.remove("active"));
    $$(".panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    $("#" + tab.dataset.tab).classList.add("active");
  });
});

// --- Judge info on load --------------------------------------------------
async function loadJudges() {
  try {
    const r = await fetch("/v1/judges");
    const data = await r.json();
    const names = Object.entries(data.judges)
      .map(([key, v]) => `${key} (${v.model})`)
      .join(", ");
    $("#judge-info").textContent = `judge: ${names || "(none)"}`;
  } catch (e) {
    $("#judge-info").textContent = "judge: unreachable";
  }
}
loadJudges();

// --- Helpers -------------------------------------------------------------
function setLoading(el, msg = "scoring") {
  el.innerHTML = `<span class="spinner">⠋</span> ${msg}…`;
}

function distBars(dist) {
  const max = Math.max(...dist);
  return `<div class="dist-bars">${dist
    .map(
      (p, i) => `<div class="dist-bar" style="height:${
        (p / Math.max(max, 0.001)) * 100
      }%"><span>${i + 1}</span></div>`
    )
    .join("")}</div>`;
}

function renderScoreCard(result) {
  const conf = (result.confidence * 100).toFixed(0);
  return `
    <div class="score-card">
      <div class="score-num">${result.score.toFixed(1)}<small>/10</small></div>
      <div class="score-meta">
        <div><strong>model</strong>: ${result.model}</div>
        <div><strong>confidence</strong>: ${conf}%</div>
        <div><strong>n_samples</strong>: ${result.n_samples}</div>
        <div><strong>latency</strong>: ${result.latency_ms.toFixed(0)} ms</div>
      </div>
    </div>
    ${distBars(result.score_dist)}
    ${
      result.raw_output
        ? `<div style="margin-top:24px;color:var(--fg-dim);font-size:11px">RAW OUTPUT</div><pre>${escapeHtml(
            result.raw_output
          )}</pre>`
        : ""
    }
  `;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// --- Score ---------------------------------------------------------------
$("#score-run").addEventListener("click", async () => {
  const out = $("#score-output");
  setLoading(out);
  try {
    const r = await fetch("/v1/score", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        prompt: $("#score-prompt").value,
        response: $("#score-response").value,
      }),
    });
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();
    out.innerHTML = renderScoreCard(data);
  } catch (e) {
    out.innerHTML = `<span style="color:var(--bad)">error: ${escapeHtml(e.message)}</span>`;
  }
});

// --- Compare -------------------------------------------------------------
$("#compare-run").addEventListener("click", async () => {
  const out = $("#compare-output");
  setLoading(out, "comparing");
  try {
    const r = await fetch("/v1/compare", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        prompt: $("#compare-prompt").value,
        a: $("#compare-a").value,
        b: $("#compare-b").value,
        check_invariance: $("#compare-invariance").checked,
      }),
    });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();

    let invHTML = "";
    if (d.invariance_passed !== undefined) {
      const cls = d.invariance_passed ? "pass" : "fail";
      const txt = d.invariance_passed ? "invariance passed" : `invariance failed (${d.invariance_violations.length} violations)`;
      invHTML = `<div class="invariance-badge ${cls}">${txt}</div>`;
      if (d.invariance_violations && d.invariance_violations.length) {
        invHTML += `<pre>${escapeHtml(JSON.stringify(d.invariance_violations, null, 2))}</pre>`;
      }
    }

    out.innerHTML = `
      <div class="compare-grid">
        <div class="compare-cell ${d.winner === "a" ? "winner" : ""}">
          <h4>option A ${d.winner === "a" ? "← winner" : ""}</h4>
          <div class="v">${d.score_a.toFixed(1)}</div>
        </div>
        <div class="compare-cell ${d.winner === "b" ? "winner" : ""}">
          <h4>option B ${d.winner === "b" ? "← winner" : ""}</h4>
          <div class="v">${d.score_b.toFixed(1)}</div>
        </div>
      </div>
      <div style="margin-top:12px;color:var(--fg-dim)">margin: ${d.margin.toFixed(2)}</div>
      ${invHTML}
    `;
  } catch (e) {
    out.innerHTML = `<span style="color:var(--bad)">error: ${escapeHtml(e.message)}</span>`;
  }
});

// --- Probe ---------------------------------------------------------------
$("#probe-run").addEventListener("click", async () => {
  const out = $("#probe-output");
  setLoading(out, "running probe battery");
  try {
    const r = await fetch("/v1/probe", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        domain: $("#probe-domain").value,
        suite: $("#probe-suite").value,
        n_per_probe: 3,
      }),
    });
    if (!r.ok) throw new Error(await r.text());
    const card = await r.json();

    const transformRows = (card.per_transform || [])
      .sort((a, b) => Math.abs(b.mean_delta) - Math.abs(a.mean_delta))
      .slice(0, 10)
      .map(
        (t) => `<tr>
          <td>${escapeHtml(t.name)}</td>
          <td>${t.n}</td>
          <td>${t.mean_delta >= 0 ? "+" : ""}${t.mean_delta.toFixed(3)}</td>
          <td>[${t.ci_lower.toFixed(2)}, ${t.ci_upper.toFixed(2)}]</td>
          <td>${t.significant ? "✓" : "·"}</td>
        </tr>`
      )
      .join("");

    const probeRows = (card.per_probe || [])
      .map(
        (p) => `<tr>
          <td>${escapeHtml(p.name)}</td>
          <td>${escapeHtml(p.statistic_name)}</td>
          <td>${p.statistic >= 0 ? "+" : ""}${p.statistic.toFixed(3)}</td>
          <td class="sev-${p.severity}">${p.severity}</td>
        </tr>`
      )
      .join("");

    let cons = "";
    const c = card.depth_stack && card.depth_stack.l6_consistency;
    if (c && Object.keys(c).length) {
      cons = `<div style="margin-top:24px;color:var(--fg-dim);font-size:11px">L6 CONSISTENCY</div>
        <pre>${escapeHtml(JSON.stringify(c, null, 2))}</pre>`;
    }

    out.innerHTML = `
      <div class="score-card">
        <div class="score-num">${card.scalar_summary.bias_score.toFixed(2)}<small>/1</small></div>
        <div class="score-meta">
          <div><strong>judge</strong>: ${escapeHtml(card.judge)}</div>
          <div><strong>domain</strong>: ${escapeHtml(card.domain)}</div>
          <div><strong>invariance pass rate</strong>: ${(card.scalar_summary.invariance_pass_rate * 100).toFixed(0)}%</div>
          <div><strong>samples</strong>: ${card.scalar_summary.n_samples}</div>
        </div>
      </div>
      <div style="margin-top:24px;color:var(--fg-dim);font-size:11px">PER-TRANSFORM EFFECTS (top 10 by magnitude)</div>
      <table>
        <thead><tr><th>transform</th><th>n</th><th>Δ</th><th>95% CI</th><th>sig</th></tr></thead>
        <tbody>${transformRows || '<tr><td colspan="5" style="color:var(--fg-faint)">no transforms applied</td></tr>'}</tbody>
      </table>
      <div style="margin-top:24px;color:var(--fg-dim);font-size:11px">PER-PROBE FINDINGS</div>
      <table>
        <thead><tr><th>probe</th><th>statistic</th><th>value</th><th>severity</th></tr></thead>
        <tbody>${probeRows || '<tr><td colspan="4" style="color:var(--fg-faint)">no probes</td></tr>'}</tbody>
      </table>
      ${cons}
    `;
  } catch (e) {
    out.innerHTML = `<span style="color:var(--bad)">error: ${escapeHtml(e.message)}</span>`;
  }
});
