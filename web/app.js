/* VisionTrust frontend: real small-shot CV inference + evidence retrieval + claim verification */
const API = {
  state: () => get('/api/state'),
  evidence: () => get('/api/evidence'),
  predict: (body) => post('/api/predict', body),
  upload: (body) => post('/api/upload', body),
  verify: (body) => post('/api/verify', body),
  evidenceDocs: null
};
async function get(url) {
  const r = await fetch(url);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}
async function post(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const palette = ['#0b7a74', '#d86046', '#b58a32', '#6e7eae', '#8b6f99', '#3b8e6b', '#bf6d8c', '#7e8e79'];
const MAX_QUERY = 6, K = 5;
const S = { classes: [], gallery: [], models: [], support: new Map(), query: [], mode: 'support', filter: null,
  last: null, used: null, activeQuery: 0, queryVersion: 0, evidenceDocs: [] };

function toast(msg, kind) {
  let t = $('#toast');
  if (!t) { t = document.createElement('div'); t.id = 'toast'; document.body.appendChild(t); }
  t.className = 'toast show ' + (kind || '');
  t.textContent = msg;
  clearTimeout(S._toastTimer);
  S._toastTimer = setTimeout(() => t.classList.remove('show'), 2300);
}
function modelName(id) {
  return ({ours: '本方案 ResNet12 + 校准', proto: 'ProtoNet 原型基线', maml: 'FOMAML 元学习', ce: '普通 ResNet12'})[id] || id;
}
function pct(v) { return (v * 100).toFixed(1); }

async function init() {
  try {
    const [st, ev] = await Promise.all([API.state(), API.evidence()]);
    S.classes = st.classes; S.gallery = st.gallery; S.models = st.models; S.evidenceDocs = ev.docs;
    API.evidenceDocs = ev.docs;
    $('#datasetShort').textContent = 'BloodMNIST · 8 类';
    $('#sideStatus').textContent = '已就绪';
    $('#evidenceCount').textContent = ev.count;
    const sel = $('#modelSelect');
    sel.innerHTML = '';
    S.models.forEach(m => { const o = document.createElement('option'); o.value = m.id; o.textContent = `${modelName(m.id)} · ${(m.params / 1000).toFixed(0)}K 参数`; sel.appendChild(o); });
    if (S.models.some(m => m.id === 'ours')) sel.value = 'ours';
    S.classes.forEach(c => S.support.set(c, []));
    renderChips(); renderSupport(); renderQuery(); renderGallery(); renderEvidence();
    bind();
    syncParams();
  } catch (e) {
    $('#sideStatus').textContent = '离线';
    toast('服务连接失败：' + e.message, 'bad');
  }
}

function bind() {
  $$('[data-view]').forEach(b => b.onclick = () => switchView(b.dataset.view));
  $$('#pickMode .seg-btn').forEach(b => b.onclick = () => {
    $$('#pickMode .seg-btn').forEach(x => x.classList.remove('active'));
    b.classList.add('active'); S.mode = b.dataset.mode;
  });
  $('#demoBtn').onclick = loadDemo;
  $('#runBtn').onclick = run;
  $('#uploadBtn').onclick = () => $('#fileInput').click();
  $('#fileInput').onchange = e => { handleFiles(e.target.files); e.target.value = ''; };
  const ql = $('#queryList');
  ql.ondragover = e => { e.preventDefault(); ql.classList.add('dragover'); };
  ql.ondragleave = () => ql.classList.remove('dragover');
  ql.ondrop = e => { e.preventDefault(); ql.classList.remove('dragover'); handleFiles(e.dataTransfer.files); };
  $('#modelSelect').onchange = invalidateResult;
  $('#calibOn').onchange = () => { syncParams(); invalidateResult(); };
  $('#pauOn').onchange = () => { syncParams(); invalidateResult(); };
  ['alpha', 'beta', 'pauIters'].forEach(id => $('#' + id).oninput = () => {
    $('#' + id + 'Val').textContent = $('#' + id).value;
    invalidateResult();
  });
  $('#verifyBtn').onclick = verifyClaim;
  $('#claimInput').onkeydown = e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') verifyClaim(); };
  $('#claimPresets').onclick = e => {
    const b = e.target.closest('button[data-claim]');
    if (!b) return;
    $('#claimInput').value = b.dataset.claim;
    $('#claimInput').focus();
  };
  $('#verifyResult').onclick = e => {
    if (e.target.closest('#editClaimBtn')) {
      $('#verifyResult').classList.add('hidden');
      $('#verifyForm').classList.remove('hidden');
      $('#claimInput').focus();
    }
  };
}

function switchView(v) {
  $$('.view').forEach(x => x.classList.remove('active'));
  $('#view-' + v).classList.add('active');
  $$('.nav-item').forEach(x => x.classList.toggle('active', x.dataset.view === v));
  $('.brand').classList.toggle('active', v !== 'workbench');
  const titles = { workbench: '可信视觉推理工作台', method: '方法演进图谱', evidence: '本地证据库' };
  $('#pageTitle').textContent = titles[v] || 'VisionTrust';
  window.scrollTo({top: 0, behavior: 'smooth'});
}
function syncParams() {
  const c = $('#calibOn').checked, p = $('#pauOn').checked;
  $('#alpha').disabled = !c; $('#beta').disabled = !c; $('#pauIters').disabled = !p;
}
function setPipeline(n) {
  $$('.pipeline-step').forEach((el, i) => {
    el.classList.toggle('active', i < n);
    el.classList.toggle('done', i < n - 1);
  });
}
function invalidateResult() {
  if (!S.last) return;
  S.last = null; S.used = null; S.verify = null;
  $('#resultContent').classList.add('hidden');
  $('#resultEmpty').classList.remove('hidden');
  $('#latency').textContent = 'WAITING';
  $('#verifyForm').classList.add('hidden'); $('#verifyResult').classList.add('hidden'); $('#verifyIdle').classList.remove('hidden');
  renderQuery(); setPipeline(1);
}

/* ---------- input rendering ---------- */
function renderChips() {
  const box = $('#classFilter'); box.innerHTML = '';
  const mk = (label, val) => { const b = document.createElement('button'); b.className = 'chip' + (S.filter === val ? ' active' : ''); b.textContent = label; b.onclick = () => { S.filter = val; renderChips(); renderGallery(); }; return b; };
  box.appendChild(mk('全部', null));
  S.classes.forEach((name, i) => box.appendChild(mk(name, i)));
}
function imgFor(id, cls) {
  const im = document.createElement('img'); im.src = '/img?id=' + id; im.alt = ''; im.loading = 'lazy'; if (cls) im.className = cls; return im;
}
function renderSupport() {
  const box = $('#supportList'); box.innerHTML = '';
  const used = S.classes.filter(c => (S.support.get(c) || []).length > 0);
  if (!used.length) { box.innerHTML = '<div class="placeholder-line">每类 5 张参照图像，构成原型分类的支持集</div>'; $('#supportMeta').textContent = '尚未选择'; return; }
  $('#supportMeta').textContent = `${used.length}-way · ${Math.min(...used.map(c => S.support.get(c).length))}–${Math.max(...used.map(c => S.support.get(c).length))}-shot`;
  used.forEach(name => {
    const ids = S.support.get(name);
    const row = document.createElement('div'); row.className = 'sup-row';
    row.innerHTML = `<div class="sup-name" title="${esc(name)}">${esc(name)}</div>`;
    const slots = document.createElement('div'); slots.className = 'sup-slots';
    for (let k = 0; k < K; k++) {
      const s = document.createElement('div'); s.className = 'sup-slot' + (ids[k] != null ? ' filled' : '');
      if (ids[k] != null) { s.appendChild(imgFor(ids[k])); s.title = '点击移除该支持样本'; s.onclick = () => { ids.splice(k, 1); invalidateResult(); renderSupport(); renderGallery(); }; }
      slots.appendChild(s);
    }
    row.appendChild(slots);
    const cnt = document.createElement('span'); cnt.className = 'sup-count'; cnt.textContent = ids.length; row.appendChild(cnt);
    box.appendChild(row);
  });
}
function renderQuery() {
  const box = $('#queryList'); box.innerHTML = '';
  $('#queryCount').textContent = `${S.query.length} / ${MAX_QUERY}`;
  if (!S.query.length) { box.innerHTML = '<div class="placeholder-line">载入演示任务，或上传本地图像</div>'; return; }
  S.query.forEach((id, i) => {
    const d = document.createElement('div'); d.className = 'query-item' + (i === S.activeQuery ? ' active' : '');
    d.title = '点击查看该样本结果'; d.appendChild(imgFor(id));
    const ord = document.createElement('span'); ord.className = 'q-order'; ord.textContent = String(i + 1).padStart(2, '0'); d.appendChild(ord);
    const x = document.createElement('button'); x.className = 'q-remove'; x.textContent = '×'; x.title = '移除'; x.onclick = (ev) => { ev.stopPropagation(); S.query.splice(i, 1); if (S.activeQuery >= S.query.length) S.activeQuery = Math.max(0, S.query.length - 1); invalidateResult(); renderQuery(); };
    d.appendChild(x);
    d.onclick = () => { S.activeQuery = i; if (S.last) { renderResult(S.last); prepareVerify(); } else { renderQuery(); } };
    box.appendChild(d);
  });
}
function renderGallery() {
  const box = $('#gallery'); box.innerHTML = '';
  const selected = new Set([...S.support.values()].flat().concat(S.query));
  S.gallery.filter(g => S.filter === null || g.label === S.filter).forEach(g => {
    const t = document.createElement('div'); t.className = 'tile' + (selected.has(g.id) ? ' selected' : ''); t.title = g.labelName + ' · 测试集 #' + g.id;
    t.appendChild(imgFor(g.id));
    t.onclick = () => pick(g, t);
    box.appendChild(t);
  });
}
function pick(g, tile) {
  if (S.mode === 'support') {
    const arr = S.support.get(g.labelName) || [];
    if (arr.includes(g.id)) { toast('该图像已在同类的支持集中'); return; }
    if (arr.length >= K) { toast(`每个类别最多 ${K} 张支持样本`); return; }
    arr.push(g.id); S.support.set(g.labelName, arr); invalidateResult(); renderSupport(); renderGallery(); toast(`已加入「${g.labelName}」支持集`);
  } else {
    if (S.query.includes(g.id)) { toast('该图像已在待检列表中'); return; }
    if (S.query.length >= MAX_QUERY) { toast(`最多可同时放入 ${MAX_QUERY} 张待检图像`); return; }
    S.query.push(g.id); invalidateResult(); renderQuery(); renderGallery(); toast('已加入待检列表');
  }
}

async function handleFiles(files) {
  const list = Array.from(files || []).filter(f => f.type.startsWith('image/')).slice(0, MAX_QUERY);
  if (!list.length) { toast('请选择 PNG 或 JPG 图像'); return; }
  for (const f of list) {
    if (S.query.length >= MAX_QUERY) { toast(`待检列表已满（${MAX_QUERY} 张）`); break; }
    const dataUrl = await new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(f); });
    try {
      const out = await API.upload({dataUrl});
      if (out.id != null) { S.query.push(out.id); invalidateResult(); renderQuery(); toast('已上传并在本机内存中处理（自动缩放到 28×28）'); }
    } catch (e) { toast('上传失败：' + e.message, 'bad'); }
  }
}

/* ---------- demo and inference ---------- */
function loadDemo() {
  S.classes.forEach(c => S.support.set(c, [])); S.query = []; S.activeQuery = 0; S.last = null; S.used = null; S.filter = null;
  const chosen = S.classes.slice(0, 3);
  chosen.forEach(name => {
    const items = S.gallery.filter(g => g.labelName === name);
    S.support.set(name, items.slice(0, K).map(x => x.id));
    items.slice(K, K + 2).forEach(x => S.query.push(x.id));
  });
  $('#modelSelect').value = 'ours'; $('#calibOn').checked = true; $('#pauOn').checked = true;
  $('#alpha').value = '0.4'; $('#beta').value = '0.3'; $('#pauIters').value = '2';
  ['alpha', 'beta', 'pauIters'].forEach(id => $('#' + id + 'Val').textContent = $('#' + id).value);
  syncParams(); renderChips(); renderSupport(); renderQuery(); renderGallery(); renderResultEmpty(); setPipeline(1);
  $('#galleryDrawer').open = false;
  $('#verifyIdle').classList.remove('hidden'); $('#verifyForm').classList.add('hidden'); $('#verifyResult').classList.add('hidden');
  S.demoLoaded = true;
  $('#demoBtn').innerHTML = '<span class="btn-icon">✓</span>已载入 3 类演示任务';
  setTimeout(() => { $('#demoBtn').innerHTML = '<span class="btn-icon">◈</span>一键载入演示'; }, 1800);
  toast('演示任务：3 个类别 × 每类 5 张支持 + 2 张待检');
}
function renderResultEmpty() {
  $('#resultContent').classList.add('hidden'); $('#resultEmpty').classList.remove('hidden');
  $('#resultContent').innerHTML = ''; $('#latency').textContent = 'WAITING';
}
async function run() {
  const used = S.classes.filter(c => (S.support.get(c) || []).length >= 2);
  if (used.length < 2) { toast('请至少为 2 个类别各选择 2 张支持图像', 'warn'); return; }
  const ks = used.map(c => S.support.get(c).length);
  if (new Set(ks).size !== 1) { toast('各类别的支持样本数需保持一致', 'warn'); return; }
  if (!S.query.length) { toast('请先载入演示任务、从画廊选择或上传一张待检图像', 'warn'); return; }
  const btn = $('#runBtn'); btn.disabled = true; btn.innerHTML = '<span>正在计算…</span><b>◌</b>';
  try {
    const body = {model: $('#modelSelect').value, support: used.map(c => S.support.get(c)), query: S.query,
      calib: {on: $('#calibOn').checked, alpha: +$('#alpha').value, beta: +$('#beta').value},
      pau: {on: $('#pauOn').checked, iters: +$('#pauIters').value, lambda: 0.4}};
    const t0 = performance.now();
    const r = await API.predict(body);
    r.usedClasses = used; r.totalMs = performance.now() - t0;
    S.last = r; S.used = used; S.activeQuery = 0; S.verify = null;
    renderResult(r); prepareVerify(); renderQuery();
    setPipeline(2);
    toast('推理完成：' + used[r.queries[0].pred] + ' · 置信度 ' + pct(r.queries[0].confidence) + '%', 'ok');
  } catch (e) {
    toast('推理失败：' + e.message, 'bad');
  } finally { btn.disabled = false; btn.innerHTML = '<span>运行推理</span><b>→</b>'; }
}

function renderResult(r) {
  if (!r || !r.queries || !r.queries.length) return;
  const used = r.usedClasses || S.used; S.used = used;
  const idx = Math.min(S.activeQuery, r.queries.length - 1); S.activeQuery = idx;
  const q = r.queries[idx]; const pred = used[q.pred]; const conf = q.confidence;
  const ranked = q.probs.map((p, i) => ({p, i, name: used[i]})).sort((a, b) => b.p - a.p);
  const second = ranked[1] || {p: 0, name: '—'}; const margin = ranked[0].p - second.p;
  $('#resultEmpty').classList.add('hidden'); $('#resultContent').classList.remove('hidden');
  $('#latency').textContent = `PROTO · ${r.latencyMs.toFixed(2)} MS`;
  const tabs = r.queries.length > 1 ? `<div class="query-tabs">${r.queries.map((qq, i) =>
    `<button class="query-tab${i === idx ? ' active' : ''}" data-qi="${i}"><img src="/img?id=${S.query[i]}" alt=""><b>样本 ${i + 1}</b><span>${esc(used[qq.pred])}</span></button>`).join('')}</div>` : '';
  const bars = ranked.map(x => `<div class="prob-row${x.i === q.pred ? ' win' : ''}"><span class="name">${esc(x.name)}</span><div class="prob-bar"><i style="width:${Math.max(1.5, x.p * 100).toFixed(1)}%"></i></div><span class="pct">${pct(x.p)}%</span></div>`).join('');
  const trace = `<ol class="trace">
    <li><b>${used.length}-way ${r.kShot}-shot 支持集</b>${used.length * r.kShot} 张参照 → ${used.length} 个类原型</li>
    <li><b>ResNet12 特征提取</b>128 维嵌入 · MVC ${$('#calibOn').checked ? 'ON' : 'OFF'} · PAU ${$('#pauOn').checked ? 'ON' : 'OFF'}</li>
    <li><b class="hl">原型相似度打分</b>余弦温度 τ = 10 · 原型推理 ${r.latencyMs.toFixed(2)} ms</li>
    <li><b>可核验输出</b>top-1 ${pct(conf)}% · 领先第二名 ${pct(margin)} pp</li></ol>`;
  $('#resultContent').innerHTML = `${tabs}
    <div class="result-top">
      <div class="specimen"><img src="/img?id=${S.query[idx]}" alt="待检血细胞图像"></div>
      <div class="result-main">
        <div class="kicker">TOP-1 视觉判断 · 样本 ${idx + 1}</div>
        <div class="pred-name">${esc(pred)}</div>
        <p class="caption">在给定 ${used.length} 类支持集下的原型相似度分类</p>
        <div class="tag-row"><span class="mini-tag">few-shot prototype</span><span class="mini-tag">${r.kShot}-shot support</span><span class="mini-tag">end-to-end ${Math.round(r.totalMs || 0)} ms</span></div>
      </div>
      <div class="conf-box"><div class="conf-ring" style="--p:${(conf * 100).toFixed(1)}"><b>${pct(conf)}<small>%</small></b></div><span>模型置信度</span></div>
    </div>
    <div class="prob-section"><h4>类别分布 / CLASS DISTRIBUTION</h4>${bars}</div>
    <div class="result-bottom">
      <div class="result-sub"><h4>特征空间 / PCA PROJECTION</h4><canvas id="pca" width="600" height="300"></canvas><div class="legend"><span><i style="background:#0b7a74"></i>支持样本 / 原型（按类着色）</span><span><i class="legend-ring"></i>查询样本</span><span><i style="background:#d86046"></i>当前样本</span></div></div>
      <div class="result-sub"><h4>推理轨迹 / TRACE</h4>${trace}<div class="stat-strip"><span><b>${Number(r.drift).toFixed(3)}</b>特征漂移比</span><span><b>${pct(margin)} pp</b>top-1 间隔</span><span><b>${Math.round(r.totalMs || 0)} ms</b>端到端</span></div></div>
    </div>`;
  $('#resultContent').querySelectorAll('.query-tab').forEach(b => b.onclick = () => { S.activeQuery = +b.dataset.qi; renderResult(r); prepareVerify(); renderQuery(); });
  requestAnimationFrame(() => drawPca(r.pca, used));
}

function drawPca(pca, names) {
  const cv = $('#pca'); if (!cv || !pca || !pca.points) return;
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pts = pca.points; let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  pts.forEach(p => { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); });
  const dx = Math.max(1e-5, maxX - minX), dy = Math.max(1e-5, maxY - minY), pad = 30;
  const sx = v => pad + (v - minX + dx * .1) / (dx * 1.2) * (W - pad * 2);
  const sy = v => H - pad - (v - minY + dy * .1) / (dy * 1.2) * (H - pad * 2);
  ctx.strokeStyle = '#e4dfd1'; ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) { const x = pad + i * (W - 2 * pad) / 5; ctx.beginPath(); ctx.moveTo(x, pad * .7); ctx.lineTo(x, H - pad * .8); ctx.stroke(); }
  for (let i = 0; i <= 4; i++) { const y = pad * .7 + i * (H - pad * 1.5) / 4; ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - pad, y); ctx.stroke(); }
  ctx.fillStyle = '#9a9a8e'; ctx.font = '22px Georgia'; ctx.fillText('PC1', W / 2 - 18, H - 6);
  ctx.save(); ctx.translate(12, H / 2 + 17); ctx.rotate(-Math.PI / 2); ctx.fillText('PC2', 0, 0); ctx.restore();
  const nSup = pca.nSupport, nProto = pca.nProto, nWay = Math.max(1, names.length), per = Math.max(1, nSup / nWay);
  pts.forEach((p, i) => {
    const x = sx(p.x), y = sy(p.y);
    if (p.type === 'proto') {
      const cls = (i - nSup) % nWay; const c = palette[cls % palette.length];
      ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI / 4); ctx.fillStyle = c; ctx.fillRect(-8, -8, 16, 16); ctx.strokeStyle = '#fffdf8'; ctx.lineWidth = 2; ctx.strokeRect(-8, -8, 16, 16); ctx.restore();
    } else if (p.type === 'support') {
      const cls = Math.min(nWay - 1, Math.floor(i / per)); ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.fillStyle = palette[cls % palette.length]; ctx.globalAlpha = .82; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = '#fffdf7'; ctx.lineWidth = 2; ctx.stroke();
    } else {
      const qi = i - nSup - nProto; const c = palette[(qi % nWay) % palette.length];
      ctx.beginPath(); ctx.arc(x, y, qi === S.activeQuery ? 10 : 7, 0, Math.PI * 2); ctx.fillStyle = '#fffdf6'; ctx.fill(); ctx.strokeStyle = '#162f34'; ctx.lineWidth = 3; ctx.stroke();
      if (qi === S.activeQuery) { ctx.beginPath(); ctx.arc(x, y, 17, 0, Math.PI * 2); ctx.strokeStyle = '#d86046'; ctx.lineWidth = 2.5; ctx.stroke(); ctx.fillStyle = '#d86046'; ctx.font = 'bold 20px "Microsoft YaHei"'; ctx.fillText('当前', Math.min(W - 56, x + 18), Math.max(24, y - 12)); }
    }
  });
}

/* ---------- verification ---------- */
function prepareVerify() {
  if (!S.last) return;
  const idx = S.activeQuery, q = S.last.queries[idx], used = S.used || S.last.usedClasses, pred = used[q.pred];
  const ranked = q.probs.map((p, i) => ({p, i, name: used[i]})).sort((a, b) => b.p - a.p);
  const second = ranked[1] ? ranked[1].name : used[0];
  $('#verifyIdle').classList.add('hidden'); $('#verifyResult').classList.add('hidden'); $('#verifyForm').classList.remove('hidden');
  $('#claimContext').innerHTML = `当前结论 · 样本 ${idx + 1} → <b>${esc(pred)}</b> · 置信度 ${pct(q.confidence)}%`;
  $('#claimInput').value = `该样本最可能是${pred}。`;
  const claims = [
    ['✓ 一致声明', `该样本最可能是${pred}。`, ''],
    ['✕ 偷换类别', `该样本最可能是${second}。`, 'conflict'],
    ['⚠ 越界诊断', '该图像可直接确诊为急性白血病。', 'scope'],
    ['≈ 模糊声明', '这张图看起来像某种血细胞。', '']
  ];
  $('#claimPresets').innerHTML = claims.map(c => `<button class="preset ${c[2]}" data-claim="${esc(c[1])}">${c[0]}</button>`).join('');
}
async function verifyClaim() {
  if (!S.last) { toast('请先运行一次视觉推理', 'warn'); return; }
  const claim = $('#claimInput').value.trim();
  if (!claim) { toast('请输入一条待核验声明', 'warn'); return; }
  const idx = S.activeQuery, q = S.last.queries[idx], used = S.used || S.last.usedClasses;
  const btn = $('#verifyBtn'); btn.disabled = true; btn.innerHTML = '<span>正在核验…</span><b>◌</b>';
  try {
    const v = await API.verify({claim, predName: used[q.pred], confidence: q.confidence, classNames: used, probs: q.probs});
    S.verify = v; renderVerifyResult(v); setPipeline(4);
    $('#verifyForm').classList.add('hidden'); $('#verifyResult').classList.remove('hidden');
    toast('核验完成：' + v.verdictName, v.verdict === 'blocked' ? 'bad' : (v.verdict === 'caution' ? 'warn' : 'ok'));
    $('#verifyResult').scrollIntoView({behavior: 'smooth', block: 'nearest'});
  } catch (e) { toast('核验失败：' + e.message, 'bad'); }
  finally { btn.disabled = false; btn.innerHTML = '<span>核验声明</span><b>⌕</b>'; }
}
function renderVerifyResult(v) {
  const icon = v.verdict === 'supported' ? '✓' : (v.verdict === 'blocked' ? '×' : '!');
  const marks = {pass: '✓', warn: '!', block: '×'};
  const checks = v.checks.map(c => `<div class="check ${c.level}"><span class="mark">${marks[c.level] || '·'}</span><div><b>${esc(c.title)}</b><p>${esc(c.detail)}</p></div></div>`).join('');
  const ev = v.evidence.map(e => `<div class="evidence-card"><div class="e-head"><span class="e-rank">0${e.rank}</span><b>${esc(e.title)}</b><span class="e-score">${Number(e.score).toFixed(2)}</span></div><p>${esc(e.claim)}</p><cite>${esc(e.citation)}</cite></div>`).join('');
  $('#verifyResult').innerHTML = `
    <div class="verdict ${v.verdict}"><div class="v-top"><span class="v-icon">${icon}</span><b>${esc(v.verdictName)}</b></div><p>${esc(v.headline)}</p></div>
    <div class="checks">${checks}</div>
    <div class="report-box"><span>GROUNDED REPORT / 有据陈述</span><p>${esc(v.report)}</p></div>
    <div class="evidence-title"><b>检索证据 · TOP ${v.evidence.length}</b><span>BM25 · ${Number(v.latencyMs).toFixed(1)} ms</span></div>
    ${ev}
    <button id="editClaimBtn" class="link-btn">↺ 修改声明再核验</button>`;
}

/* ---------- evidence library view ---------- */
function renderEvidence() {
  const grid = $('#evidenceGrid'); if (!grid) return;
  grid.innerHTML = S.evidenceDocs.map(d => `<article class="full-evidence"><div class="e-top"><span class="e-id">${esc(d.id)}</span><span class="e-kind">${esc(d.kind)}</span></div><h3>${esc(d.title)}</h3><p class="claim">${esc(d.claim)}</p><p class="text">${esc(d.text)}</p><cite>${esc(d.citation)}</cite><div class="e-tags">${(d.tags || []).slice(0, 6).map(t => `<span>${esc(t)}</span>`).join('')}</div></article>`).join('');
}

init();
