// Draait in de achtergrond: spraakherkenning (Whisper) en sprekerherkenning, volledig op het apparaat.
import { pipeline, AutoProcessor, AutoModel, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowLocalModels = false;
env.useBrowserCache = true;

const SR = 16000;
const post = (type, data = {}) => self.postMessage({ type, ...data });

/* ---------- download-voortgang over alle bestanden ---------- */
function progressTracker(label) {
  const files = {};
  return p => {
    if (p.status === 'progress' && p.total) {
      files[p.file] = [p.loaded, p.total];
      let l = 0, t = 0; for (const k in files) { l += files[k][0]; t += files[k][1]; }
      post('download', { label, loaded: l, total: t });
    }
  };
}

/* ---------- modellen laden (met terugval) ---------- */
let asr = null, asrKey = '';
async function loadAsr(quality, webgpu, f16) {
  const key = quality + webgpu + f16;
  if (asr && asrKey === key) return asr;
  asr = null;
  const tries = [];
  if (quality === 'best' && webgpu) {
    tries.push(['onnx-community/whisper-large-v3-turbo', { device: 'webgpu', dtype: { encoder_model: f16 ? 'fp16' : 'q4', decoder_model_merged: 'q4' } }]);
  }
  if (webgpu) tries.push(['onnx-community/whisper-small', { device: 'webgpu', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' } }]);
  tries.push(['onnx-community/whisper-small', { device: 'wasm', dtype: 'q8' }]);
  tries.push(['Xenova/whisper-small', { device: 'wasm', dtype: 'q8' }]);
  let lastErr;
  for (const [id, opts] of tries) {
    try {
      post('status', { msg: 'Spraakmodel laden (' + id.split('/')[1] + ', ' + opts.device + ')...' });
      asr = await pipeline('automatic-speech-recognition', id, { ...opts, progress_callback: progressTracker('Spraakmodel') });
      asrKey = key;
      post('model', { name: id.split('/')[1], device: opts.device });
      return asr;
    } catch (e) { lastErr = e; console.warn('Laden mislukt', id, opts, e); }
  }
  throw lastErr;
}

let spkProc = null, spkModel = null;
async function loadSpk() {
  if (spkModel) return;
  post('status', { msg: 'Stemmenmodel laden...' });
  const id = 'Xenova/wavlm-base-plus-sv';
  const cb = progressTracker('Stemmenmodel');
  spkProc = await AutoProcessor.from_pretrained(id, { progress_callback: cb });
  spkModel = await AutoModel.from_pretrained(id, { device: 'wasm', dtype: 'q8', progress_callback: cb });
}

/* ---------- audio in stukken knippen op stille momenten ---------- */
function cutPoints(audio, target = 60 * SR, search = 6 * SR) {
  const cuts = [0];
  let pos = target;
  while (pos < audio.length - 20 * SR) {
    const from = Math.max(cuts[cuts.length - 1] + SR, pos - search), to = Math.min(audio.length, pos + search);
    const win = SR / 10; let best = pos, bestE = Infinity;
    for (let s = from; s + win < to; s += win / 2) {
      let e = 0; for (let i = s; i < s + win; i += 4) e += audio[i] * audio[i];
      if (e < bestE) { bestE = e; best = s + win / 2; }
    }
    cuts.push(Math.round(best)); pos = Math.round(best) + target;
  }
  cuts.push(audio.length);
  return cuts;
}

/* ---------- clustering van stemmen ---------- */
const norm = v => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return v.map(x => x / s); };
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function cluster(embs, weights, n) {
  // agglomeratief, gemiddelde koppeling op cosinus-gelijkenis
  let cl = embs.map((e, i) => ({ m: [i], c: e.slice(), w: weights[i] }));
  const centroid = c => norm(c.m.reduce((a, i) => a.map((x, k) => x + embs[i][k] * weights[i]), new Array(embs[0].length).fill(0)));
  const THRESH = 0.72;
  while (cl.length > 1) {
    let bi = 0, bj = 1, bs = -2;
    for (let i = 0; i < cl.length; i++) for (let j = i + 1; j < cl.length; j++) {
      const s = dot(cl[i].c, cl[j].c); if (s > bs) { bs = s; bi = i; bj = j; }
    }
    if (n ? cl.length <= n : bs < THRESH) break;
    const m = { m: cl[bi].m.concat(cl[bj].m), w: cl[bi].w + cl[bj].w }; m.c = centroid(m);
    cl.splice(bj, 1); cl[bi] = m;
  }
  if (!n) { // heel kleine groepjes (ruis) bij de dichtstbijzijnde stem voegen
    const total = weights.reduce((a, b) => a + b, 0);
    let small;
    while (cl.length > 1 && (small = cl.findIndex(c => c.w < total * 0.04)) >= 0) {
      const s = cl.splice(small, 1)[0];
      let bi = 0, bs = -2; cl.forEach((c, i) => { const v = dot(c.c, s.c); if (v > bs) { bs = v; bi = i; } });
      cl[bi].m.push(...s.m); cl[bi].w += s.w; cl[bi].c = centroid(cl[bi]);
    }
  }
  // volgorde: wie het eerst spreekt is Spreker A
  cl.sort((a, b) => Math.min(...a.m) - Math.min(...b.m));
  const lab = new Array(embs.length);
  cl.forEach((c, k) => c.m.forEach(i => lab[i] = k));
  return lab;
}

/* ---------- hoofdtaak ---------- */
self.onmessage = async ({ data }) => {
  if (data.type !== 'run') return;
  const { audio, quality, speakers, webgpu, f16 } = data;
  try {
    const tr = await loadAsr(quality, webgpu, f16);
    await loadSpk();

    // 1. tekst
    const cuts = cutPoints(audio);
    const segs = [];
    for (let k = 0; k < cuts.length - 1; k++) {
      post('status', { msg: 'Tekst herkennen...' });
      post('progress', { stage: 'asr', done: cuts[k], total: audio.length });
      const part = audio.subarray(cuts[k], cuts[k + 1]);
      const off = cuts[k] / SR;
      const out = await tr(part, { language: 'dutch', task: 'transcribe', return_timestamps: true, chunk_length_s: 30, stride_length_s: 5 });
      for (const c of out.chunks || [{ text: out.text, timestamp: [0, part.length / SR] }]) {
        const t = (c.text || '').trim(); if (!t) continue;
        const s = (c.timestamp[0] ?? 0) + off, e = (c.timestamp[1] ?? part.length / SR) + off;
        // lange blokken per zin opsplitsen (tijd naar verhouding van de lengte), zodat een
        // sprekerwissel binnen een blok toch herkend wordt
        const parts = t.match(/[^.!?…]+[.!?…]+["')\]]*\s*|[^.!?…]+$/g)?.map(x => x.trim()).filter(Boolean) || [t];
        const dur = Math.max(e, s + 0.2) - s, tot = parts.reduce((a, x) => a + x.length, 0);
        let cur = s;
        for (const x of parts) { const d = dur * x.length / tot; segs.push({ start: cur, end: cur + d, text: x }); cur += d; }
      }
      post('partial', { segs });
    }
    post('progress', { stage: 'asr', done: audio.length, total: audio.length });
    if (!segs.length) throw new Error('Geen spraak gevonden in de opname.');

    // 2. stemmen
    let labels = segs.map(() => 0);
    if (speakers !== 1) {
      post('status', { msg: 'Sprekers herkennen...' });
      const embs = [], weights = [];
      for (let i = 0; i < segs.length; i++) {
        const sg = segs[i];
        let a = Math.round(sg.start * SR), b = Math.round(sg.end * SR);
        const mid = (a + b) / 2, minL = 1.0 * SR, maxL = 8 * SR;
        if (b - a < minL) { a = mid - minL / 2; b = mid + minL / 2; }
        if (b - a > maxL) { a = mid - maxL / 2; b = mid + maxL / 2; }
        a = Math.max(0, Math.round(a)); b = Math.min(audio.length, Math.round(b));
        const inputs = await spkProc(audio.slice(a, b));
        const { embeddings } = await spkModel(inputs);
        embs.push(norm(Array.from(embeddings.data)));
        weights.push(sg.end - sg.start);
        post('progress', { stage: 'spk', done: i + 1, total: segs.length });
      }
      labels = cluster(embs, weights, speakers || 0);
    }

    // 3. samenvoegen tot beurten
    const utt = [];
    segs.forEach((sg, i) => {
      const s = 'Spreker ' + String.fromCharCode(65 + labels[i]);
      const last = utt[utt.length - 1];
      if (last && last.s === s && sg.start - last.end < 4) { last.text += ' ' + sg.text; last.end = sg.end; }
      else utt.push({ s, start: Math.round(sg.start * 1000), end: sg.end, text: sg.text });
    });
    utt.forEach(u => delete u.end);
    post('done', { utterances: utt });
  } catch (e) {
    console.error(e);
    post('error', { msg: e?.message || String(e) });
  }
};
