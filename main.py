import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

load_dotenv()

from agents import SQUAD_CHECKPOINTS, run_pitch_squad  # noqa: E402
from schemas import SquadRequest  # noqa: E402

app = FastAPI(title="AetherFlow Multi-Agent Squad — B2B Account & Pitch Engine")


@app.get("/health")
async def health():
    return {
        "status": "running",
        "module": "Multi-Agent B2B Outbound & Pitch Squad",
        "key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "active_threads": len(SQUAD_CHECKPOINTS),
    }


@app.get("/api/state/{session_id}")
async def get_state(session_id: str):
    state = SQUAD_CHECKPOINTS.get(session_id)
    if not state:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    return state.model_dump()


@app.post("/api/chat")
async def chat_endpoint(req: SquadRequest):
    if not req.message.strip():
        return JSONResponse(status_code=400, content={"error": "Message cannot be empty"})
    result = run_pitch_squad(session_id=req.session_id, message=req.message)
    return result.model_dump()


@app.get("/", response_class=HTMLResponse)
async def index_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AetherFlow Multi-Agent Squad — B2B Pitch Engine</title>
  <style>
    :root { --bg:#090d16; --card:#111827; --border:#1f2937; --text:#f8fafc; --muted:#94a3b8; --accent:#2563eb; --ok:#10b981; }
    * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
    body { background:var(--bg); color:var(--text); display:flex; justify-content:center; height:100dvh; }
    .app { width:100%; max-width:620px; background:var(--card); display:flex; flex-direction:column; height:100dvh; border-left:1px solid var(--border); border-right:1px solid var(--border); }
    .hdr { padding:13px 16px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:8px; }
    .hdr h1 { font-size:15px; font-weight:800; display:flex; align-items:center; gap:7px; }
    .pill { font-size:10px; background:rgba(37,99,235,0.2); color:#93c5fd; padding:2px 7px; border-radius:999px; border:1px solid rgba(59,130,246,0.4); }
    .hdr p { font-size:11px; color:var(--muted); margin-top:2px; }
    .btn-sm { background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:8px; padding:6px 10px; font-size:11.5px; cursor:pointer; }
    .msgs { flex:1; overflow-y:auto; padding:14px; display:flex; flex-direction:column; gap:12px; }
    .msg { max-width:94%; padding:12px 14px; border-radius:12px; font-size:13.5px; line-height:1.52; white-space:pre-wrap; }
    .msg.user { align-self:flex-end; background:var(--accent); color:#fff; }
    .msg.bot { align-self:flex-start; background:#0b1220; border:1px solid var(--border); }
    .meta-row { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }
    .m-badge { font-size:11px; font-weight:700; padding:3px 8px; border-radius:6px; background:rgba(16,185,129,0.16); color:#34d399; border:1px solid rgba(16,185,129,0.35); }
    .m-tier { font-size:11px; font-weight:700; padding:3px 8px; border-radius:6px; background:#1e293b; color:#e2e8f0; }
    .trace-box { background:#131c31; border:1px solid #263554; border-radius:8px; padding:8px 10px; margin-bottom:8px; font-size:11.5px; color:#cbd5e1; }
    .trace-row { margin:3px 0; }
    .ag-tag { display:inline-block; font-size:10px; font-weight:700; padding:1px 6px; border-radius:4px; margin-right:6px; background:rgba(59,130,246,0.22); color:#93c5fd; }
    .chips { display:flex; gap:6px; overflow-x:auto; padding:8px 12px; border-top:1px solid var(--border); background:#0b1220; scrollbar-width:none; }
    .chips::-webkit-scrollbar { display:none; }
    .chip { flex-shrink:0; background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:999px; padding:6px 11px; font-size:11.5px; cursor:pointer; }
    .bar { display:flex; gap:8px; padding:10px 12px; border-top:1px solid var(--border); background:#0b1220; }
    .bar input { flex:1; background:#111827; color:#fff; border:1px solid #334155; border-radius:10px; padding:10px 12px; font-size:14px; outline:none; }
    .bar button { background:var(--accent); color:#fff; border:none; border-radius:10px; padding:0 16px; font-weight:600; cursor:pointer; }
    .modal { position:fixed; inset:0; background:rgba(0,0,0,0.68); display:none; align-items:center; justify-content:center; padding:14px; z-index:50; }
    .modal-box { background:#0f172a; border:1px solid var(--border); border-radius:12px; padding:16px; width:100%; max-width:560px; max-height:82vh; overflow-y:auto; }
    pre { font-size:11.5px; color:#a7f3d0; white-space:pre-wrap; word-break:break-word; margin-top:8px; }
  </style>
</head>
<body>
  <div class="app">
    <div class="hdr">
      <div>
        <h1>AetherFlow Multi-Agent Squad <span class="pill">Category 2 &bull; #2</span></h1>
        <p>Scout &rarr; ROI Strategist &rarr; Copywriter &rarr; QA Critic</p>
      </div>
      <button class="btn-sm" onclick="openState()">Inspect State</button>
    </div>

    <div class="msgs" id="msgs">
      <div class="msg bot"><b>Multi-Agent B2B Outbound Squad Ready.</b>
Four specialized roles hand off state in sequence—<b>Scout</b> identifies bottlenecks, <b>ROI Strategist</b> computes INR value &amp; package tier, <b>Copywriter</b> drafts outreach, and <b>QA Critic</b> verifies quality before approval.</div>
    </div>

    <div class="chips">
      <button class="chip" onclick="sendPreset('Pitch a D2C skincare brand in Bengaluru on COD RTO and WhatsApp support')">1. D2C Brand Pitch</button>
      <button class="chip" onclick="sendPreset('Pitch a multi-chair dental clinic in Bengaluru on lead follow-up & booking')">2. Dental Clinic Pitch</button>
      <button class="chip" onclick="sendPreset('Pitch a performance marketing agency for white-label AI bot delivery')">3. Agency Partner Pitch</button>
    </div>

    <form class="bar" onsubmit="onSubmit(event)">
      <input id="inp" type="text" placeholder="Enter target company or sector (e.g., Pitch a clinic in Bengaluru)..." autocomplete="off" required />
      <button type="submit">Run Squad</button>
    </form>
  </div>

  <div class="modal" id="modal" onclick="if(event.target===this)this.style.display='none'">
    <div class="modal-box">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>Checkpointed MultiAgentState</strong>
        <button class="btn-sm" onclick="document.getElementById('modal').style.display='none'">Close</button>
      </div>
      <pre id="modalBody">Loading...</pre>
    </div>
  </div>

  <script>
    const sessionId = 'squad_' + Math.random().toString(36).slice(2, 9);
    const msgs = document.getElementById('msgs');
    const inp = document.getElementById('inp');

    function addBubble(role, text, data = null) {
      const wrap = document.createElement('div');
      wrap.className = 'msg ' + role;

      if (role === 'bot' && data) {
        const mRow = document.createElement('div');
        mRow.className = 'meta-row';
        const b1 = document.createElement('span');
        b1.className = 'm-badge';
        b1.textContent = `${data.company_name} • ~₹${Number(data.estimated_monthly_leakage_inr || 0).toLocaleString('en-IN')}/mo`;
        const b2 = document.createElement('span');
        b2.className = 'm-tier';
        b2.textContent = data.recommended_tier;
        mRow.appendChild(b1);
        mRow.appendChild(b2);
        wrap.appendChild(mRow);

        if (data.traces && data.traces.length) {
          const tBox = document.createElement('div');
          tBox.className = 'trace-box';
          const head = document.createElement('div');
          head.style.fontWeight = '700';
          head.style.marginBottom = '4px';
          head.textContent = `Handoff Trace (${data.status} | revisions: ${data.revision_count})`;
          tBox.appendChild(head);

          data.traces.forEach(t => {
            const row = document.createElement('div');
            row.className = 'trace-row';
            const tag = document.createElement('span');
            tag.className = 'ag-tag';
            tag.textContent = t.agent;
            row.appendChild(tag);
            row.appendChild(document.createTextNode(t.summary + (t.detail ? ` — ${t.detail}` : '')));
            tBox.appendChild(row);
          });
          wrap.appendChild(tBox);
        }
      }

      const body = document.createElement('div');
      body.textContent = text;
      wrap.appendChild(body);
      msgs.appendChild(wrap);
      msgs.scrollTop = msgs.scrollHeight;
      return wrap;
    }

    function sendPreset(txt) {
      inp.value = txt;
      onSubmit(new Event('submit'));
    }

    async function onSubmit(e) {
      e.preventDefault();
      const text = inp.value.trim();
      if (!text) return;
      inp.value = '';
      addBubble('user', text);
      const loading = addBubble('bot', 'Running Scout -> ROI Strategist -> Copywriter -> QA Critic...');

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, message: text })
        });
        const data = await res.json();
        loading.remove();
        addBubble('bot', data.reply, data);
      } catch (err) {
        loading.textContent = 'Request failed. Check server logs.';
      }
    }

    async function openState() {
      document.getElementById('modal').style.display = 'flex';
      const res = await fetch('/api/state/' + encodeURIComponent(sessionId));
      const data = await res.json();
      document.getElementById('modalBody').textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>"""
