"""Self-contained interactive operations dashboard served by FastAPI."""

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SmartSupport AI — Enterprise Ticket Intelligence</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111a2e;
      --border: #23304d;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, Segoe UI, system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      padding: 1.25rem 2rem;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
    }
    h1 { margin: 0; font-size: 1.25rem; }
    .subtitle { color: var(--muted); font-size: 0.875rem; }
    main {
      max-width: 1200px;
      margin: 1.5rem auto;
      padding: 0 1.25rem 3rem;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1.25rem;
    }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem;
    }
    .full { grid-column: 1 / -1; }
    h2 { margin-top: 0; font-size: 1.05rem; color: var(--accent); }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin: 0.6rem 0 0.25rem; }
    input, textarea, select {
      width: 100%;
      background: #090e1a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.55rem 0.7rem;
      font-family: inherit;
    }
    button {
      margin-top: 0.85rem;
      background: var(--accent);
      color: #061322;
      border: none;
      border-radius: 6px;
      padding: 0.6rem 1rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary { background: #1e293b; color: var(--text); border: 1px solid var(--border); }
    .badge {
      display: inline-block;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }
    .ok { background: rgba(34,197,94,.16); color: var(--ok); }
    .warn { background: rgba(245,158,11,.18); color: var(--warn); }
    .danger { background: rgba(239,68,68,.18); color: var(--danger); }
    pre {
      background: #090e1a;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.8rem;
      overflow-x: auto;
      font-size: 0.8rem;
      white-space: pre-wrap;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { text-align: left; padding: 0.45rem 0.5rem; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; }
    @media (max-width: 700px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } }
    .stat-box {
      background: #090e1a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.75rem;
    }
    .stat-val { font-size: 1.25rem; font-weight: 700; }
    .stat-lbl { font-size: 0.75rem; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>SmartSupport AI — Enterprise Ticket Intelligence &amp; MLOps</h1>
      <div class="subtitle">
        Queue Routing · Priority · Rule-Based SLA Risk · PII Redaction · Drift &amp; Feedback
      </div>
    </div>
    <div id="healthBadge" class="badge warn">Checking service...</div>
  </header>

  <main>
    <section class="card">
      <h2>1. Live Ticket Triage</h2>
      <label for="subj">Subject (optional)</label>
      <input id="subj" placeholder="VPN authentication failure on corporate laptop" />
      <label for="body">Ticket Body</label>
      <textarea
        id="body"
        rows="5"
        placeholder="Account 123456789012 cannot connect to VPN. Contact alice@corp.com."
      ></textarea>
      <label for="age">Ticket Age (hours, for rule-based SLA risk)</label>
      <input id="age" type="number" min="0" step="0.5" value="2" />
      <button onclick="runPredict()">Analyze Ticket</button>
      <div id="predictOut" style="margin-top:0.8rem;"></div>
    </section>

    <section class="card">
      <h2>2. Agent Feedback Correction (Retraining Capture)</h2>
      <label for="fbPredId">Prediction ID</label>
      <input id="fbPredId" placeholder="Auto-filled after prediction" />
      <label for="fbQueue">Corrected Queue (optional)</label>
      <input id="fbQueue" list="queueOptions" placeholder="e.g. Technical Support" />
      <datalist id="queueOptions"></datalist>
      <label for="fbPriority">Corrected Priority (optional)</label>
      <select id="fbPriority">
        <option value="">-- keep predicted --</option>
        <option value="low">low</option>
        <option value="medium">medium</option>
        <option value="high">high</option>
      </select>
      <label for="fbNotes">Notes</label>
      <input id="fbNotes" placeholder="Reason for agent override" />
      <button class="secondary" onclick="submitFeedback()">Submit Correction</button>
      <div id="feedbackOut" style="margin-top:0.8rem;"></div>
    </section>

    <section class="card full">
      <h2>3. Batch CSV Triage</h2>
      <div class="subtitle">
        Upload a CSV with <code>subject,body</code> columns (up to 50 rows per batch).
      </div>
      <input id="csvFile" type="file" accept=".csv" style="margin-top:0.5rem;" />
      <button class="secondary" onclick="runCsvBatch()">Run Batch Prediction</button>
      <div id="batchOut" style="margin-top:0.8rem;"></div>
    </section>

    <section class="card full">
      <h2>4. Operations, Model Registry &amp; Drift Summary</h2>
      <div id="opsStats" class="stats-grid"></div>
      <div style="margin-top:1rem;">
        <button class="secondary" onclick="refreshOps()">Refresh Metrics &amp; Drift</button>
      </div>
      <div id="modelTable" style="margin-top:1rem;"></div>
      <pre id="driftBox" style="margin-top:1rem;">Loading drift report...</pre>
    </section>
  </main>

  <script>
    function escapeHtml(val) {
      return String(val ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    function renderPre(containerId, objOrText) {
      const container = document.getElementById(containerId);
      container.innerHTML = '';
      const pre = document.createElement('pre');
      pre.textContent = typeof objOrText === 'string'
        ? objOrText
        : JSON.stringify(objOrText, null, 2);
      container.appendChild(pre);
    }

    async function runPredict() {
      const payload = {
        subject: document.getElementById('subj').value || null,
        body: document.getElementById('body').value,
        ticket_age_hours: parseFloat(document.getElementById('age').value || '0')
      };
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) {
        renderPre('predictOut', data);
        return;
      }
      document.getElementById('fbPredId').value = data.prediction_id;
      const reviewBadge = data.needs_human_review
        ? '<span class="badge warn">Human Review Flagged</span>'
        : '<span class="badge ok">Auto-Routable</span>';
      const piiBadge = data.pii_detected
        ? '<span class="badge danger">PII Redacted Before Log</span>'
        : '<span class="badge ok">No PII Flagged</span>';
      const qPct = (data.queue_confidence * 100).toFixed(1);
      const pPct = (data.priority_confidence * 100).toFixed(1);
      const slaTxt = `${data.sla_risk.risk_level} (${data.sla_risk.risk_score}, `
        + `target ${data.sla_risk.target_response_hours}h)`;
      const phrasesTxt = (data.key_phrases || []).join(', ');
      const outEl = document.getElementById('predictOut');
      outEl.innerHTML = `
        <p>${reviewBadge} ${piiBadge}</p>
        <p><strong>Queue:</strong> ${escapeHtml(data.queue)} (${escapeHtml(qPct)}%) |
           <strong>Priority:</strong> ${escapeHtml(data.priority)} (${escapeHtml(pPct)}%)</p>
        <p><strong>SLA Risk (${escapeHtml(data.sla_risk.basis)}):</strong>
           ${escapeHtml(slaTxt)}</p>
        <p><strong>Sentiment:</strong> ${escapeHtml(data.sentiment)} |
           <strong>Key phrases:</strong> ${escapeHtml(phrasesTxt)}</p>
        <p><strong>Model versions:</strong>
           ${escapeHtml(data.queue_model_version)} / ${escapeHtml(data.priority_model_version)}</p>
      `;
      const pre = document.createElement('pre');
      pre.textContent = data.redacted_text || '';
      outEl.appendChild(pre);
      refreshOps();
    }

    async function submitFeedback() {
      const payload = {
        prediction_id: document.getElementById('fbPredId').value,
        corrected_queue: document.getElementById('fbQueue').value || null,
        corrected_priority: document.getElementById('fbPriority').value || null,
        agent_notes: document.getElementById('fbNotes').value || null
      };
      const res = await fetch('/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      renderPre('feedbackOut', data);
      refreshOps();
    }

    async function runCsvBatch() {
      const input = document.getElementById('csvFile');
      if (!input.files.length) return;
      const form = new FormData();
      form.append('file', input.files[0]);
      const res = await fetch('/predict/csv', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) {
        renderPre('batchOut', data);
        return;
      }
      const rows = (data.predictions || []).map(p => {
        const qConf = escapeHtml((p.queue_confidence * 100).toFixed(0));
        const pConf = escapeHtml((p.priority_confidence * 100).toFixed(0));
        return `
        <tr>
          <td>${escapeHtml(String(p.prediction_id || '').slice(0, 8))}</td>
          <td>${escapeHtml(p.queue)} (${qConf}%)</td>
          <td>${escapeHtml(p.priority)} (${pConf}%)</td>
          <td>${escapeHtml(p.sla_risk && p.sla_risk.risk_level)}</td>
          <td>${p.pii_detected ? 'Yes' : 'No'}</td>
          <td>${p.needs_human_review ? 'Review' : 'Auto'}</td>
        </tr>`;
      }).join('');
      const errNote = (data.errors && data.errors.length)
        ? ` | ${escapeHtml(data.errors.length)} row error(s)`
        : '';
      const truncNote = data.truncated ? ' | truncated to row limit' : '';
      const cnt = escapeHtml(data.count);
      const ms = escapeHtml(data.total_latency_ms);
      document.getElementById('batchOut').innerHTML = `
        <p>Processed ${cnt} tickets in ${ms} ms${errNote}${truncNote}.</p>
        <table>
          <thead>
            <tr><th>ID</th><th>Queue</th><th>Priority</th><th>SLA</th><th>PII</th><th>Gate</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
      refreshOps();
    }

    async function refreshOps() {
      const [rRes, mRes, sRes] = await Promise.all([
        fetch('/ready'),
        fetch('/model-info'),
        fetch('/metrics/summary')
      ]);

      const hb = document.getElementById('healthBadge');
      hb.className = 'badge ' + (rRes.ok ? 'ok' : 'warn');
      hb.textContent = rRes.ok ? 'API Ready · Champions Loaded' : 'Degraded · Models Not Loaded';

      if (mRes.status === 401 || sRes.status === 401) {
        document.getElementById('opsStats').innerHTML = '';
        document.getElementById('modelTable').innerHTML = '';
        document.getElementById('driftBox').textContent =
          'Admin authentication enabled (SMARTSUPPORT_ADMIN_KEY required '
          + 'for /model-info and /metrics/summary).';
        return;
      }

      const modelInfo = mRes.ok ? await mRes.json() : {};
      const summary = sRes.ok ? await sRes.json() : {};

      const qLabels = ((modelInfo.active_champions || {}).queue || {}).labels || [];
      if (qLabels.length) {
        document.getElementById('queueOptions').innerHTML = qLabels
          .map(lbl => `<option value="${escapeHtml(lbl)}"></option>`)
          .join('');
      }

      const st = summary.stats || {};
      const revRate = ((st.human_review_rate || 0) * 100).toFixed(1);
      document.getElementById('opsStats').innerHTML = `
        <div class="stat-box">
          <div class="stat-val">${escapeHtml(st.total_predictions || 0)}</div>
          <div class="stat-lbl">Logged Predictions</div>
        </div>
        <div class="stat-box">
          <div class="stat-val">${escapeHtml(revRate)}%</div>
          <div class="stat-lbl">Human Review Rate</div>
        </div>
        <div class="stat-box">
          <div class="stat-val">${escapeHtml(st.pii_flagged_count || 0)}</div>
          <div class="stat-lbl">PII Flagged &amp; Redacted</div>
        </div>
        <div class="stat-box">
          <div class="stat-val">${escapeHtml(st.total_feedback || 0)}</div>
          <div class="stat-lbl">Agent Corrections</div>
        </div>
      `;

      const lb = modelInfo.leaderboard || [];
      if (lb.length) {
        const rows = lb.map(r => `
          <tr>
            <td>${escapeHtml(r.task)}</td>
            <td>${escapeHtml(r.model_name)}</td>
            <td>${escapeHtml(r.val_macro_f1)}</td>
            <td>${escapeHtml(r.test_macro_f1)}</td>
            <td>${escapeHtml(r.val_latency_p95_ms)} ms</td>
            <td>${escapeHtml(r.model_size_mb)} MB</td>
            <td>${r.is_champion ? '<span class="badge ok">Champion</span>' : ''}</td>
          </tr>`).join('');
        document.getElementById('modelTable').innerHTML = `
          <table>
            <thead>
              <tr>
                <th>Task</th><th>Model</th><th>Val Macro-F1</th>
                <th>Test Macro-F1</th><th>p95 Latency</th><th>Size</th><th>Status</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>`;
      }
      const driftJson = JSON.stringify(summary.drift || {}, null, 2);
      document.getElementById('driftBox').textContent = driftJson;
    }

    refreshOps();
  </script>
</body>
</html>
"""
