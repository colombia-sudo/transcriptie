// Draait in de achtergrond: spraakherkenning (Whisper) en sprekerherkenning, volledig op het apparaat.
import { pipeline, AutoProcessor, AutoModel, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowLocalModels = false;
env.useBrowserCache = true;

const SR = 16000;
const post = (type, data = {}) => self.postMessage({ type, ...data });

/* ---------- downloaden in stukken, direct naar schijf ----------
   Grote modelbestanden worden in stukken van 16 MB opgehaald en meteen opgeslagen.
   Valt de verbinding of de pagina weg, dan gaat de volgende keer het downloaden verder
   waar het was. Het complete bestand komt in de cache die transformers.js zelf gebruikt. */
const HF = 'https://huggingface.co/';
const PART = 16 * 1024 * 1024;
const SUFFIX = { fp32: '', fp16: '_fp16', q8: '_quantized', int8: '_int8', uint8: '_uint8', q4: '_q4', q4f16: '_q4f16', bnb4: '_bnb4' };
const sizeCache = {};

async function fetchRetry(url, opts, tries = 4) {
  for (let i = 0; ; i++) {
    try {
      const r = await fetch(url, opts);
      if (r.ok) return r;
      if (i >= tries - 1 || r.status < 500) throw new Error('Download mislukt (HTTP ' + r.status + ')');
    } catch (e) { if (i >= tries - 1) throw new Error('Download onderbroken: ' + (e.message || e) + '. Controleer je internet en probeer opnieuw.'); }
    await new Promise(r => setTimeout(r, 1500 * (i + 1)));
  }
}

async function fileSizes(model) {
  if (!sizeCache[model]) {
    const r = await fetchRetry(HF + 'api/models/' + model + '/tree/main/onnx');
    sizeCache[model] = Object.fromEntries((await r.json()).map(f => [f.path, f.size]));
  }
  return sizeCache[model];
}

async function ensureFiles(model, files, label) {
  const cache = await caches.open('transformers-cache');
  const parts = await caches.open('tr-parts');
  const sizes = await fileSizes(model);
  const todo = []; let total = 0, loaded = 0, lastPost = 0;
  for (const f of files) {
    const url = HF + model + '/resolve/main/' + f, size = sizes[f];
    if (!size) throw new Error('Modelbestand niet gevonden: ' + f);
    total += size;
    if (await cache.match(url)) loaded += size; else todo.push({ url, size });
  }
  const report = force => { const now = Date.now(); if (force || now - lastPost > 300) { lastPost = now; post('download', { label, loaded, total }); } };
  report(true);
  for (const { url, size } of todo) {
    const n = Math.ceil(size / PART), start = loaded;
    let rangeOk = true;
    for (let i = 0; i < n; i++) {
      const key = url + '?part=' + i, a = i * PART, b = Math.min(size, a + PART) - 1;
      if (await parts.match(key)) { loaded += b - a + 1; report(); continue; }
      let r;
      try { r = await fetchRetry(url, { headers: { Range: `bytes=${a}-${b}` } }); }
      catch (e) { if (i === 0) { rangeOk = false; break; } throw e; }
      if (r.status !== 206) { rangeOk = false; r.body?.cancel(); break; }
      const blob = await r.blob();
      if (blob.size !== b - a + 1) throw new Error('Download onvolledig, probeer opnieuw.');
      await parts.put(key, new Response(blob));
      loaded += blob.size; report();
    }
    if (rangeOk) {
      const blobs = [];
      for (let i = 0; i < n; i++) blobs.push(await (await parts.match(url + '?part=' + i)).blob());
      await cache.put(url, new Response(new Blob(blobs), { headers: { 'content-length': String(size) } }));
      for (let i = 0; i < n; i++) await parts.delete(url + '?part=' + i);
    } else {
      // server doet niet aan stukjes: in één keer, maar wel direct naar schijf
      loaded = start;
      const r = await fetchRetry(url);
      const counted = r.body.pipeThrough(new TransformStream({ transform(c, ctl) { loaded += c.byteLength; report(); ctl.enqueue(c); } }));
      await cache.put(url, new Response(counted, { headers: { 'content-length': String(size) } }));
    }
    report(true);
  }
}

function onnxFiles(dtype, names) {
  return names.map(n => 'onnx/' + n + SUFFIX[typeof dtype === 'string' ? dtype : dtype[n]] + '.onnx');
}

/* ---------- modellen laden (met terugval) ---------- */
let asr = null, asrKey = '';
async function loadAsr(quality, webgpu, f16) {
  const key = quality + webgpu + f16;
  if (asr && asrKey === key) return asr;
  asr = null;
  const tries = [];
  if (quality === 'best' && webgpu) {
    tries.push(['onnx-community/whisper-large-v3-turbo_timestamped', { device: 'webgpu', dtype: f16
      ? { encoder_model: 'q4f16', decoder_model_merged: 'q4f16' }     // ± 565 MB
      : { encoder_model: 'q4', decoder_model_merged: 'q4' } }]);      // ± 760 MB
  }
  if (webgpu) tries.push(['onnx-community/whisper-small_timestamped', { device: 'webgpu', dtype: f16
      ? { encoder_model: 'fp16', decoder_model_merged: 'q4f16' }      // ± 320 MB
      : { encoder_model: 'fp32', decoder_model_merged: 'q4' } }]);    // ± 590 MB
  tries.push(['onnx-community/whisper-small_timestamped', { device: 'wasm', dtype: 'q8' }]);   // ± 250 MB
  let lastErr;
  for (const [id, opts] of tries) {
    try {
      await ensureFiles(id, onnxFiles(opts.dtype, ['encoder_model', 'decoder_model_merged']), 'Spraakmodel');
      post('status', { msg: 'Spraakmodel starten...' });
      asr = await pipeline('automatic-speech-recognition', id, opts);
      asrKey = key;
      post('model', { name: id.split('/')[1], device: opts.device });
      return asr;
    } catch (e) {
      lastErr = e; console.warn('Laden mislukt', id, opts, e);
      if (/Download/.test(e.message)) throw e;   // netwerkprobleem: niet nog een ander model gaan downloaden
    }
  }
  throw lastErr;
}

let spkProc = null, spkModel = null;
async function loadSpk() {
  if (spkModel) return;
  post('status', { msg: 'Stemmenmodel laden...' });
  const id = 'Xenova/wavlm-base-plus-sv';
  await ensureFiles(id, ['onnx/model_quantized.onnx'], 'Stemmenmodel');
  spkProc = await AutoProcessor.from_pretrained(id);
  spkModel = await AutoModel.from_pretrained(id, { device: 'wasm', dtype: 'q8' });
}

/* ---------- audio in stukken knippen op stille momenten ---------- */
function cutPoints(audio, target = 24 * SR, search = 5 * SR) {   // stukken van max. 29 s, geknipt op de stilste plek
  const cuts = [0];
  let pos = target;
  while (pos < audio.length - 6 * SR) {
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

// Robuust groeperen: alleen zinnen van minstens 1 s die op meerdere andere lijken mogen een groep
// beginnen (zo krijgt een kuchje of geruis geen eigen "spreker"), daarna k-means op cosinus.
function cluster(E, dur, n) {
  const N = E.length;
  const S = E.map(a => E.map(b => dot(a, b)));
  let rel = dur.map((d, i) => d >= 1 ? i : -1).filter(i => i >= 0);
  if (rel.length < 2) rel = E.map((_, i) => i);
  const dens = E.map((_, i) => rel.filter(j => S[i][j] > 0.8).length);
  let ok = rel.filter(i => dens[i] >= 3); if (!ok.length) ok = rel;
  const central = i => ok.reduce((a, j) => a + S[i][j] * dur[j], 0);
  const seeds = [ok.reduce((b, i) => central(i) > central(b) ? i : b, ok[0])];
  const maxK = n || 6;
  while (seeds.length < maxK) {
    const near = i => Math.max(...seeds.map(s => S[i][s]));
    const c = ok.reduce((b, i) => near(i) < near(b) ? i : b, ok[0]);
    if (!n && near(c) >= 0.75) break;      // automatisch: geen duidelijk andere stem meer
    if (seeds.includes(c)) break;
    seeds.push(c);
  }
  const k = seeds.length;
  let C = seeds.map(i => E[i].slice()), lab = new Array(N).fill(0);
  for (let it = 0; it < 30; it++) {
    lab = E.map(e => { let b = 0, bs = -2; C.forEach((c, j) => { const v = dot(e, c); if (v > bs) { bs = v; b = j; } }); return b; });
    C = C.map((c, j) => {
      const m = rel.filter(i => lab[i] === j); if (!m.length) return c;
      return norm(m.reduce((a, i) => a.map((x, q) => x + E[i][q] * dur[i]), new Array(c.length).fill(0)));
    });
  }
  return { lab, C };
}

// zinnen die Whisper verzint bij stilte of geruis
const JUNK = /^[^A-Za-zÀ-ÿ0-9]*$|amara\.org|ondertitel(d|ing)/i;

/* ---------- hoofdtaak ---------- */
self.onmessage = async ({ data }) => {
  if (data.type !== 'run') return;
  const { audio, quality, speakers, webgpu, f16 } = data;
  const startAt = data.startAt || 0;
  try {
    const tr = await loadAsr(quality, webgpu, f16);
    await loadSpk();

    // 1. tekst
    const cuts = cutPoints(audio);
    const segs = (data.prevSegs || []).slice();
    for (let k = 0; k < cuts.length - 1; k++) {
      if (cuts[k + 1] <= startAt) continue;   // al gedaan in een vorige sessie
      post('status', { msg: 'Tekst herkennen...' });
      post('progress', { stage: 'asr', done: cuts[k], total: audio.length });
      const part = audio.slice(cuts[k], cuts[k + 1]);   // kopie: de bibliotheek mag het origineel niet raken
      const off = cuts[k] / SR;
      const out = await tr(part, { language: 'dutch', task: 'transcribe', return_timestamps: 'word' });
      // woorden samenvoegen tot zinnen; ook knippen bij een pauze, want daar wisselen sprekers meestal
      let cur = null;
      const flush = () => { if (cur && cur.text.trim()) segs.push({ start: cur.start, end: Math.max(cur.end, cur.start + 0.2), text: cur.text.trim() }); cur = null; };
      for (const w of out.chunks || []) {
        const t = w.text || ''; if (!t.trim()) continue;
        const ws = (w.timestamp[0] ?? 0) + off, we = (w.timestamp[1] ?? w.timestamp[0] ?? 0) + off;
        if (cur && ws - cur.end > 0.6) flush();
        if (!cur) cur = { start: ws, end: we, text: '' };
        cur.text += t; cur.end = we;
        if (/[.!?…]["')\]]*$/.test(t.trim())) flush();
      }
      flush();
      if (!out.chunks?.length && out.text?.trim()) segs.push({ start: off, end: off + part.length / SR, text: out.text.trim() });
      post('partial', { segs, done: cuts[k + 1], total: audio.length });
    }
    post('progress', { stage: 'asr', done: audio.length, total: audio.length });
    for (let i = segs.length - 1; i >= 0; i--) if (JUNK.test(segs[i].text)) segs.splice(i, 1);
    if (!segs.length) throw new Error('Geen spraak gevonden in de opname.');

    // 2. stemmen
    let labels = segs.map(() => 0);
    if (speakers !== 1) {
      post('status', { msg: 'Sprekers herkennen...' });
      const win = sg => {           // meetstuk: minstens 1 s, hoogstens 4 s (midden van de zin)
        let a = Math.round(sg.start * SR), b = Math.round(sg.end * SR);
        const mid = (a + b) / 2, minL = 1.0 * SR, maxL = 4 * SR;
        if (b - a < minL) { a = mid - minL / 2; b = mid + minL / 2; }
        if (b - a > maxL) { a = mid - maxL / 2; b = mid + maxL / 2; }
        return [Math.max(0, Math.round(a)), Math.min(audio.length, Math.round(b))];
      };
      const embOf = async (a, b) => { const { embeddings } = await spkModel(await spkProc(audio.slice(a, b))); return norm(Array.from(embeddings.data)); };
      const embs = [], weights = segs.map(sg => sg.end - sg.start);
      for (let i = 0; i < segs.length; i++) {
        embs.push(await embOf(...win(segs[i])));
        post('progress', { stage: 'spk', done: i + 1, total: segs.length });
      }
      let { lab, C } = cluster(embs, weights, speakers || 0);
      const conf = i => Math.max(...C.map(c => dot(embs[i], c)));
      // twijfelgevallen: twee extra metingen op verschoven stukjes, neem de meest consistente
      const weak = embs.map((_, i) => i).filter(i => C.length > 1 && conf(i) < 0.7);
      for (const i of weak) {
        const [a, b] = win(segs[i]), sh = Math.round(Math.min(0.25 * SR, (b - a) * 0.15));
        const es = [embs[i], await embOf(a + sh, b), await embOf(a, b - sh)];
        const sc = es.map((e, j) => es.reduce((t, f, q) => t + (q === j ? 0 : dot(e, f)), 0));
        embs[i] = es[sc.indexOf(Math.max(...sc))];
      }
      if (weak.length) ({ lab, C } = cluster(embs, weights, speakers || 0));
      // nog steeds onduidelijk (vaak heel kort): zelfde spreker als de dichtstbijzijnde zin
      const sure = embs.map((_, i) => C.length < 2 || conf(i) >= 0.6);
      labels = lab.map((l, i) => {
        if (sure[i]) return l;
        let p = i - 1, q = i + 1;
        while (p >= 0 && !sure[p]) p--;
        while (q < segs.length && !sure[q]) q++;
        const gp = p >= 0 ? segs[i].start - segs[p].end : Infinity, gq = q < segs.length ? segs[q].start - segs[i].end : Infinity;
        return gp === Infinity && gq === Infinity ? l : lab[gp <= gq ? p : q];
      });
      // wie het eerst spreekt is Spreker A
      const first = []; labels.forEach(l => { if (!first.includes(l)) first.push(l); });
      labels = labels.map(l => first.indexOf(l));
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
