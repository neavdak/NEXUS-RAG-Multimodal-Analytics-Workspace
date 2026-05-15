/* ============================================================
   NEXUS RAG — app.js
   Frontend logic: chat, insights, upload, pipeline, report
   ============================================================
   Powered by Ollama (local LLM) — no API key required.
   Make sure Ollama is running: ollama serve
   ============================================================ */

const OLLAMA_URL = 'http://localhost:11434/api/chat';
const BACKEND    = 'http://localhost:8000';
let   OLLAMA_MODEL = 'llama3:8b';   // auto-detected from backend on load

/* ── SAMPLE DOCUMENT REGISTRY ─────────────────────────────── */
const SAMPLE_DOCS = [
  { name: 'Q3_Financial_Report.pdf',  type: 'pdf', size: '2.4 MB', status: 'ready' },
  { name: 'architecture_diagram.png', type: 'img', size: '840 KB', status: 'ready' },
  { name: 'sensor_logs_oct.csv',      type: 'csv', size: '1.1 MB', status: 'ready' },
  { name: 'system_errors.log',        type: 'log', size: '320 KB', status: 'ready' },
  { name: 'research_paper.pdf',       type: 'pdf', size: '3.8 MB', status: 'ready' },
];

/* ── PIPELINE STAGE DEFINITIONS ───────────────────────────── */
const PIPELINE_STAGES = [
  {
    num: '1', state: 'done', name: 'Data Ingestion',
    desc: 'Parses PDF pages, extracts image regions, tokenizes CSV rows, and chunks raw log text into semantic segments.',
    role: 'Data Ingestion Engineer',
    tags: ['PyMuPDF', 'Pillow', 'Pandas', 'tiktoken']
  },
  {
    num: '2', state: 'done', name: 'OCR + Vision Processing',
    desc: 'Runs OCR on image-heavy PDFs and rasterized charts; sends diagram regions to multimodal LLM for visual grounding.',
    role: 'Data Ingestion Engineer',
    tags: ['Tesseract', 'Claude Vision', 'OpenCV']
  },
  {
    num: '3', state: 'done', name: 'Embedding & Vector Store',
    desc: 'Converts text chunks to dense vectors; stores in a FAISS index with metadata filters for modality and source doc.',
    role: 'Vector DB Specialist',
    tags: ['FAISS', 'sentence-transformers', 'ChromaDB']
  },
  {
    num: '4', state: 'active', name: 'Retrieval + Reranking',
    desc: 'Runs cosine similarity search; applies cross-encoder reranking for precision; merges multimodal context windows.',
    role: 'Vector DB Specialist',
    tags: ['MMR', 'cross-encoder', 'BM25 hybrid']
  },
  {
    num: '5', state: 'active', name: 'LLM Prompt Chaining',
    desc: 'Constructs grounded prompts with retrieved chunks; chains tool calls for multi-hop reasoning across document types.',
    role: 'LLM / Prompt Engineer',
    tags: ['Claude API', 'prompt chaining', 'guardrails']
  },
  {
    num: '6', state: 'idle', name: 'Response Synthesis',
    desc: 'Assembles citations, source metadata, and structured summaries; routes to report generation or streaming chat.',
    role: 'Full-Stack Developer',
    tags: ['streaming', 'citations', 'React']
  },
];

/* ── STATE ─────────────────────────────────────────────────── */
let uploadQueue        = [];
let queryCount         = 23;
let isTyping           = false;
let conversationHistory = [];
let lastReportText     = '';

/* ── TAB SWITCHING ─────────────────────────────────────────── */
function switchTab(tab) {
  document.querySelectorAll('.topbar-tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  const tabs = ['chat', 'insights', 'upload', 'pipeline', 'report'];
  const idx = tabs.indexOf(tab);
  if (idx !== -1) document.querySelectorAll('.topbar-tab')[idx].classList.add('active');
  const panel = document.getElementById('panel-' + tab);
  if (panel) panel.classList.add('active');
  if (tab === 'pipeline') renderPipeline();
  if (tab === 'insights') renderInsightsStatic();
}

/* ── SIDEBAR DOCS ──────────────────────────────────────────── */
function renderDocs() {
  const list = document.getElementById('docList');
  list.innerHTML = SAMPLE_DOCS.map((d, i) => `
    <div class="doc-item ${i === 0 ? 'active' : ''}" onclick="selectDoc(this)">
      <div class="doc-icon ${d.type}">${d.type.toUpperCase()}</div>
      <div class="doc-meta">
        <div class="doc-name">${d.name}</div>
        <div class="doc-size">${d.size}</div>
      </div>
      <div class="doc-status ${d.status}"></div>
    </div>`).join('');
  renderCtxChips();
}

function renderCtxChips() {
  document.getElementById('ctxChips').innerHTML = SAMPLE_DOCS.map(d =>
    `<span class="ctx-chip" style="opacity:0.5" onclick="toggleChip(this)">${d.name.split('.')[0].slice(0,14)}</span>`
  ).join('');
}

function toggleChip(el) {
  el.style.opacity = el.style.opacity === '1' ? '0.5' : '1';
}

function selectDoc(el) {
  document.querySelectorAll('.doc-item').forEach(d => d.classList.remove('active'));
  el.classList.add('active');
}

/* ── PIPELINE RENDER ───────────────────────────────────────── */
function renderPipeline() {
  const flow = document.getElementById('pipeFlow');
  flow.innerHTML = PIPELINE_STAGES.map((s, i) => `
    <div class="pipe-stage">
      <div class="pipe-line-col">
        <div class="pipe-node ${s.state}">${s.num}</div>
        ${i < PIPELINE_STAGES.length - 1 ? '<div class="pipe-connector"></div>' : ''}
      </div>
      <div class="pipe-card">
        <div class="pipe-card-name">${s.name}</div>
        <div class="pipe-card-desc">${s.desc}</div>
        <div class="pipe-card-role">→ ${s.role}</div>
        <div class="pipe-card-meta">${s.tags.map(t => `<span class="pipe-tag">${t}</span>`).join('')}</div>
      </div>
    </div>`).join('');
}

/* ── INSIGHTS STATIC CHARTS ────────────────────────────────── */
function renderInsightsStatic() {
  const entities = [
    { label: 'Financials', val: 87, color: '#f87171' },
    { label: 'Tech Terms', val: 74, color: '#00d4ff' },
    { label: 'Entities',   val: 63, color: '#a78bfa' },
    { label: 'Dates',      val: 51, color: '#fbbf24' },
    { label: 'Metrics',    val: 46, color: '#10b981' },
  ];
  document.getElementById('entityBars').innerHTML = entities.map(e => `
    <div class="bar-row">
      <span class="bar-label">${e.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${e.val}%;background:${e.color}"></div></div>
      <span class="bar-val">${e.val}%</span>
    </div>`).join('');

  const modalities = [
    { label: 'PDF Text',    val: 58, color: '#f87171' },
    { label: 'Image/Chart', val: 22, color: '#00d4ff' },
    { label: 'Sensor/CSV',  val: 14, color: '#10b981' },
    { label: 'Log Files',   val: 6,  color: '#fbbf24' },
  ];
  document.getElementById('modalityBars').innerHTML = modalities.map(m => `
    <div class="bar-row">
      <span class="bar-label">${m.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${m.val}%;background:${m.color}"></div></div>
      <span class="bar-val">${m.val}%</span>
    </div>`).join('');

  const meta = [
    ['Total Chunks',  '142'],
    ['Avg Chunk Size','~380 tokens'],
    ['Vector Dims',   '1536'],
    ['Index Type',    'FAISS IVF'],
    ['Similarity',    'Cosine'],
    ['Reranker',      'Cross-Encoder'],
  ];
  document.getElementById('metaTable').innerHTML = meta.map(([k, v]) => `
    <div class="kv-row"><span class="kv-key">${k}</span><span class="kv-val">${v}</span></div>`
  ).join('');
}

/* ── INSIGHTS AI GENERATION ────────────────────────────────── */
async function generateInsights() {
  const el = document.getElementById('insightsOverview');
  el.innerHTML = '<div style="display:flex;align-items:center;gap:8px;color:var(--text3)"><div class="spinner"></div> Analyzing documents with Claude...</div>';

  const prompt = `You are a multimodal document analysis AI. I have 5 documents:
  1. Q3_Financial_Report.pdf — quarterly financial data with revenue charts
  2. architecture_diagram.png — system architecture diagram
  3. sensor_logs_oct.csv — IoT sensor readings with timestamps
  4. system_errors.log — server error logs
  5. research_paper.pdf — ML research paper

  In 3-4 concise sentences, provide a high-level analytical overview of what cross-modal insights exist across these documents and what patterns are worth investigating. Be specific and technical.`;

  const text = await callClaude([{ role: 'user', content: prompt }], null);
  el.innerHTML = `<div style="font-size:13px;color:var(--text2);line-height:1.7">${text}</div>`;
  lastReportText = text;
  updateReport(text);
}

/* ── CHAT FUNCTIONS ────────────────────────────────────────── */
function addMessage(role, content, sources) {
  const area  = document.getElementById('chatArea');
  const time  = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const label = role === 'user' ? 'YOU' : 'NEXUS';
  const div   = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = `
    <span class="msg-label">${label} · ${time}</span>
    <div class="msg-bubble">${content}</div>
    ${sources ? `<div class="source-chips">${sources.map(s => `<span class="source-chip">⎆ ${s}</span>`).join('')}</div>` : ''}`;
  area.appendChild(div);
  area.scrollTop = area.scrollHeight;
  return div;
}

function showThinking() {
  const area = document.getElementById('chatArea');
  const div  = document.createElement('div');
  div.className = 'msg ai';
  div.id = 'thinking';
  div.innerHTML = `
    <span class="msg-label">NEXUS · processing</span>
    <div class="msg-bubble"><div class="thinking-dots"><span></span><span></span><span></span></div></div>`;
  area.appendChild(div);
  area.scrollTop = area.scrollHeight;
}

async function sendMessage() {
  const input = document.getElementById('chatInput');
  const btn   = document.getElementById('sendBtn');
  const query = input.value.trim();
  if (!query || isTyping) return;

  isTyping = true;
  btn.disabled = true;
  queryCount++;
  document.getElementById('statQ').textContent = queryCount;

  addMessage('user', query);
  input.value = '';
  input.style.height = 'auto';
  showThinking();

  const RAG_SYSTEM = `You are NEXUS, an intelligent multimodal RAG assistant.
You have access to these documents:
- Q3_Financial_Report.pdf: quarterly financial data, revenue charts, profit/loss summaries
- architecture_diagram.png: system architecture diagram showing microservices and data flow
- sensor_logs_oct.csv: IoT sensor readings with timestamps, temperature, pressure, humidity, vibration columns
- system_errors.log: server error logs with timestamps, severity levels, stack traces
- research_paper.pdf: ML research paper on transformer architectures

Answer as if you have retrieved relevant chunks from these documents.
Be specific, cite document names, reference data points. Keep responses under 220 words.
Format with line breaks for readability.`;

  conversationHistory.push({ role: 'user', content: query });
  const reply = await callClaude(conversationHistory, RAG_SYSTEM);
  conversationHistory.push({ role: 'assistant', content: reply });

  document.getElementById('thinking')?.remove();
  const sources = inferSources(query);
  addMessage('ai', reply.replace(/\n/g, '<br>'), sources);

  isTyping = false;
  btn.disabled = false;
}

function inferSources(query) {
  const q    = query.toLowerCase();
  const srcs = [];
  if (q.includes('financ') || q.includes('revenue') || q.includes('q3') || q.includes('profit'))
    srcs.push('Q3_Financial_Report.pdf');
  if (q.includes('sensor') || q.includes('temperature') || q.includes('reading') || q.includes('iot'))
    srcs.push('sensor_logs_oct.csv');
  if (q.includes('error') || q.includes('log') || q.includes('crash') || q.includes('anomal'))
    srcs.push('system_errors.log');
  if (q.includes('arch') || q.includes('diagram') || q.includes('system') || q.includes('service'))
    srcs.push('architecture_diagram.png');
  if (q.includes('paper') || q.includes('research') || q.includes('method') || q.includes('model'))
    srcs.push('research_paper.pdf');
  if (srcs.length === 0)
    srcs.push(...SAMPLE_DOCS.slice(0, 2).map(d => d.name));
  return srcs;
}

/* ── OLLAMA API CALL ───────────────────────────────────────── */
async function callClaude(messages, system) {
  // Build Ollama message list (system goes first if provided)
  const ollamaMessages = [];
  if (system) ollamaMessages.push({ role: 'system', content: system });
  ollamaMessages.push(...messages);

  try {
    const res = await fetch(OLLAMA_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model:    OLLAMA_MODEL,
        messages: ollamaMessages,
        stream:   false,
      }),
    });

    if (!res.ok) {
      const txt = await res.text();
      return `Ollama error ${res.status}: ${txt}`;
    }

    const data = await res.json();
    return data.message?.content || 'No response from model.';
  } catch (e) {
    return `Ollama connection error: ${e.message}. Is Ollama running? (ollama serve)`;
  }
}

/* ── REPORT ────────────────────────────────────────────────── */
function updateReport(insightText) {
  const now = new Date().toLocaleString();
  document.getElementById('reportMeta').textContent =
    `Generated: ${now} · Documents: ${SAMPLE_DOCS.length} · Engine: Claude Sonnet`;

  const findings = [
    'Cross-modal correlation detected between sensor anomalies and system error timestamps.',
    'Q3 financial report references infrastructure costs aligned with architecture diagram components.',
    'Research paper methodology section contains 3 embedded figures requiring visual extraction.',
    'Log file ERROR density peaks correlate with CSV sensor spikes — suggests a causal link.',
  ];

  document.getElementById('reportBody').innerHTML = `
    <div class="report-section">
      <div class="rs-title">Executive Summary</div>
      <div class="rs-body">${insightText.replace(/\n/g, '<br>')}</div>
    </div>
    <div class="report-section">
      <div class="rs-title">Key Findings</div>
      ${findings.map((f, i) => `
        <div class="finding-item">
          <span class="finding-idx">[${String(i + 1).padStart(2, '0')}]</span>
          <span class="finding-text">${f}</span>
        </div>`).join('')}
    </div>
    <div class="report-section">
      <div class="rs-title">Document Index</div>
      ${SAMPLE_DOCS.map(d => `
        <div class="kv-row">
          <span class="kv-key">${d.name}</span>
          <span class="kv-val" style="font-size:11px;color:var(--text3)">${d.size} · ${d.type.toUpperCase()}</span>
        </div>`).join('')}
    </div>`;

  document.getElementById('exportBar').style.display = 'flex';
  lastReportText = insightText;
}

/* ── EXPORT FUNCTIONS ──────────────────────────────────────── */
function exportJSON() {
  const data = {
    generated: new Date().toISOString(),
    documents: SAMPLE_DOCS,
    insights:  lastReportText,
    queries:   queryCount,
    metadata:  { chunks: 142, vectorDims: 1536, indexType: 'FAISS IVF' },
  };
  downloadFile('nexus_report.json', JSON.stringify(data, null, 2), 'application/json');
}

function exportMarkdown() {
  const md = `# NEXUS RAG — Analysis Report
Generated: ${new Date().toLocaleString()}

## Documents
${SAMPLE_DOCS.map(d => `- **${d.name}** (${d.size})`).join('\n')}

## Executive Summary
${lastReportText}

## Key Findings
1. Cross-modal correlation detected between sensor anomalies and system error timestamps.
2. Q3 financial report references infrastructure costs aligned with architecture diagram components.
3. Research paper methodology section contains 3 embedded figures requiring visual extraction.
4. Log file ERROR density peaks correlate with CSV sensor spikes — suggests a causal link.
`;
  downloadFile('nexus_report.md', md, 'text/markdown');
}

function copyReport() {
  const text = document.getElementById('reportBody')?.innerText || '';
  navigator.clipboard.writeText(text).then(() => alert('Report copied to clipboard!'));
}

function downloadFile(filename, content, type) {
  const blob = new Blob([content], { type });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/* ── FILE UPLOAD ───────────────────────────────────────────── */
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('dropZone').classList.add('dragover');
}

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('dropZone').classList.remove('dragover');
  addToQueue(Array.from(e.dataTransfer.files));
}

function handleFileSelect(e) {
  addToQueue(Array.from(e.target.files));
}

function addToQueue(files) {
  files.forEach(f => {
    if (!uploadQueue.find(q => q.name === f.name)) {
      uploadQueue.push({ name: f.name, size: (f.size / 1024).toFixed(0) + ' KB', progress: 0 });
    }
  });
  renderQueue();
  document.getElementById('processBtn').style.display = uploadQueue.length ? 'block' : 'none';
}

function renderQueue() {
  document.getElementById('uploadQueue').innerHTML = uploadQueue.map((f, i) => `
    <div class="queue-item">
      <span class="queue-name">${f.name}</span>
      <div class="progress-bar"><div class="progress-fill" id="prog-${i}" style="width:${f.progress}%"></div></div>
      <span class="queue-pct" id="pct-${i}">${f.progress}%</span>
    </div>`).join('');
}

function processFiles() {
  const btn = document.getElementById('processBtn');
  btn.textContent = '⚙ Processing...';
  btn.disabled = true;

  let completed = 0;
  uploadQueue.forEach((f, i) => {
    let p = 0;
    const iv = setInterval(() => {
      p = Math.min(p + Math.random() * 18 + 5, 100);
      f.progress = Math.round(p);
      const el  = document.getElementById(`prog-${i}`);
      const pEl = document.getElementById(`pct-${i}`);
      if (el)  el.style.width = f.progress + '%';
      if (pEl) pEl.textContent = f.progress + '%';

      if (p >= 100) {
        clearInterval(iv);
        f.progress = 100;
        SAMPLE_DOCS.push({ name: f.name, type: getFileType(f.name), size: f.size, status: 'ready' });
        document.getElementById('statDocs').textContent = SAMPLE_DOCS.length;
        const curChunks = parseInt(document.getElementById('statChunks').textContent);
        document.getElementById('statChunks').textContent = curChunks + Math.floor(Math.random() * 20 + 10);
        renderDocs();
        completed++;
        if (completed === uploadQueue.length) {
          btn.textContent = '✓ All Ingested';
          setTimeout(() => {
            uploadQueue = [];
            renderQueue();
            btn.textContent = '⚡ Ingest & Embed All';
            btn.disabled = false;
            btn.style.display = 'none';
            switchTab('chat');
          }, 1500);
        }
      }
    }, 80);
  });
}

function getFileType(name) {
  const ext = name.split('.').pop().toLowerCase();
  if (ext === 'pdf') return 'pdf';
  if (['png','jpg','jpeg','gif','webp'].includes(ext)) return 'img';
  if (ext === 'csv') return 'csv';
  return 'log';
}

/* ── INPUT HELPERS ─────────────────────────────────────────── */
function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

/* ── INIT ──────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', async () => {
  renderDocs();
  renderInsightsStatic();

  // Auto-detect Ollama model from backend health endpoint
  try {
    const r = await fetch(`${BACKEND}/health`, { signal: AbortSignal.timeout(3000) });
    if (r.ok) {
      const data = await r.json();
      if (data.llm) {
        OLLAMA_MODEL = data.llm.replace('ollama/', '');
        console.log('[NEXUS] Using model:', OLLAMA_MODEL);
      }
    }
  } catch (_) {
    console.log('[NEXUS] Backend not reachable, using default model:', OLLAMA_MODEL);
  }
});
