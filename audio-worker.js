/* Splits a song into stems (Spleeter 4-stem network, MIT, Deezer) and finds its tempo. */
const N = 4096, HOP = 1024, BINS = 1024, T = 512, EDGE = 32, NAMES = ['vocals', 'drums', 'bass', 'other'];
const make = n => {
  const cos = new Float32Array(n / 2), sin = new Float32Array(n / 2), rev = new Uint32Array(n), bits = Math.log2(n);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) if (i >> b & 1) r |= 1 << (bits - 1 - b); rev[i] = r; }
  return (re, im) => {
    for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let s = 2; s <= n; s <<= 1) {
      const h = s >> 1, step = n / s;
      for (let i = 0; i < n; i += s) for (let j = 0, k = 0; j < h; j++, k += step) {
        const a = i + j, b = a + h, x = re[b] * cos[k] - im[b] * sin[k], y = re[b] * sin[k] + im[b] * cos[k];
        re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
      }
    }
  };
};
const hann = n => Float32Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));

let nets;
async function load(note) {
  if (nets) return nets;
  importScripts('lib/ort.wasm.min.js');
  const base = self.location.href.replace(/[^/]*$/, '');
  const get = async (path, seen) => {
    const r = await fetch(base + path); if (!r.ok) throw new Error('Could not load ' + path);
    if (!r.body) return new Uint8Array(await r.arrayBuffer());
    const rd = r.body.getReader(), parts = []; let n = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; seen(value.length); }
    const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out;
  };
  let bytes = 0; const seen = n => { bytes += n; note(bytes); };
  const wasm = await get('lib/ort-wasm-simd.wasm', seen);
  ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = { 'ort-wasm-simd.wasm': URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' })) };
  const got = [];
  for (const n of NAMES) got.push(await ort.InferenceSession.create(await get(`models/${n}.onnx`, seen), { executionProviders: ['wasm'], enableMemPattern: true }));
  return nets = got;
}

async function split(l, r) {
  const net = await load(b => postMessage({ loading: b }));
  const fft = make(N), win = hann(N), len = l.length, pad = N - HOP, frames = Math.ceil((len + pad) / HOP);
  const out = NAMES.map(() => [new Int16Array(len), new Int16Array(len)]);
  const ring = [0, 1, 2].map(() => [new Float32Array(N), new Float32Array(N)]);
  const re = new Float32Array(N), im = new Float32Array(N), Zr = new Float32Array(T * N), Zi = new Float32Array(T * N);
  const mag = new Float32Array(2 * T * BINS), clamp = v => v > 32767 ? 32767 : v < -32768 ? -32768 : Math.round(v);
  const full = N / 2 + 1, mask = [new Float32Array(full), new Float32Array(full)], t0 = Date.now();
  for (let c = 0; c < frames; c += T - 2 * EDGE) {
    for (let t = 0; t < T; t++) {
      const f = c - EDGE + t, at = f * HOP - pad;
      for (let i = 0; i < N; i++) { const p = at + i, ok = f >= 0 && p >= 0 && p < len; re[i] = ok ? l[p] / 32768 * win[i] : 0; im[i] = ok ? r[p] / 32768 * win[i] : 0; }
      fft(re, im); Zr.set(re, t * N); Zi.set(im, t * N);
      for (let k = 0; k < BINS; k++) {
        const j = (N - k) % N, a = re[k], b = im[k], x = re[j], y = im[j];
        mag[t * BINS + k] = Math.hypot(a + x, b - y) / 2; mag[(T + t) * BINS + k] = Math.hypot(b + y, x - a) / 2;
      }
    }
    const P = [];
    for (const s of net) {
      const q = (await s.run({ mag: new ort.Tensor('float32', mag, [1, 2, T, BINS]) })).logit.data;
      for (let i = 0; i < q.length; i++) { const v = 1 / (1 + Math.exp(-q[i])); q[i] = v * v + 1e-10; }
      P.push(q);
    }
    for (let t = EDGE; t < T - EDGE; t++) {
      const f = c - EDGE + t; if (f >= frames) break;
      const at = f * HOP - pad;
      for (let s = 0; s < 3; s++) {
        for (let ch = 0; ch < 2; ch++) {
          const o = (ch * T + t) * BINS, m = mask[ch]; let hi = 0;
          for (let k = 0; k < BINS; k++) { const i = o + k; m[k] = P[s][i] / (P[0][i] + P[1][i] + P[2][i] + P[3][i]); if (k >= 896) hi += m[k]; }
          m.fill(hi / 128, BINS); // the network stops at 11 kHz: carry its top band upward
        }
        for (let k = 0; k <= N / 2; k++) {
          const j = (N - k) % N, a = Zr[t * N + k], b = Zi[t * N + k], x = Zr[t * N + j], y = Zi[t * N + j];
          const lr = (a + x) / 2 * mask[0][k], li = (b - y) / 2 * mask[0][k], rr = (b + y) / 2 * mask[1][k], ri = (x - a) / 2 * mask[1][k];
          // conjugated, so the forward FFT acts as the inverse
          re[k] = lr - ri; im[k] = -(li + rr); re[j] = lr + ri; im[j] = -(rr - li);
        }
        fft(re, im);
        const [L, R] = ring[s];
        for (let i = 0; i < N; i++) { const g = win[i] / (1.5 * N); L[i] += re[i] * g; R[i] -= im[i] * g; }
        for (let i = 0; i < HOP; i++) { const p = at + i; if (p >= 0 && p < len) { out[s][0][p] = clamp(L[i] * 32768); out[s][1][p] = clamp(R[i] * 32768); } }
        for (const A of ring[s]) { A.copyWithin(0, HOP); A.fill(0, N - HOP); }
      }
    }
    const done = Math.min(1, (c + T - 2 * EDGE) / frames);
    postMessage({ progress: done, left: (Date.now() - t0) / 1000 * (1 - done) / done });
  }
  for (let ch = 0; ch < 2; ch++) { const src = ch ? r : l; for (let i = 0; i < len; i++) out[3][ch][i] = clamp(src[i] - out[0][ch][i] - out[1][ch][i] - out[2][ch][i]); }
  return out;
}

// Tempo: spectral flux, autocorrelation, then a steady beat grid fitted over the whole song.
function tempo(l, r, sr) {
  const n = 1024, hop = 441, fft = make(n), win = hann(n), F = Math.floor((l.length - n) / hop);
  if (F < 300) return null;
  const env = new Float32Array(F), prev = new Float32Array(n / 2), re = new Float32Array(n), im = new Float32Array(n);
  for (let f = 0; f < F; f++) {
    for (let i = 0; i < n; i++) { re[i] = (l[f * hop + i] + r[f * hop + i]) / 65536 * win[i]; im[i] = 0; }
    fft(re, im); let s = 0;
    for (let k = 1; k < n / 2; k++) { const v = Math.log1p(20 * Math.hypot(re[k], im[k])), d = v - prev[k]; if (d > 0) s += d * (k < 6 ? 6 : 1); prev[k] = v; }
    env[f] = s;
  }
  const e = new Float32Array(F); let sum = 0; const W = 40;
  for (let i = 0; i < F + W; i++) { if (i < F) sum += env[i]; if (i >= 2 * W) sum -= env[i - 2 * W]; const j = i - W; if (j >= 0 && j < F) e[j] = Math.max(0, env[j] - sum / (2 * W)); }
  const fps = sr / hop, ac = lag => { let s = 0; for (let i = 0; i + lag < F; i++) s += e[i] * e[i + lag]; return s / (F - lag); };
  let best = [0, 0];
  for (let b = 60; b <= 200; b += 0.5) {
    const L = 60 * fps / b, v = ac(Math.round(L)) + 0.5 * ac(Math.round(2 * L)) + 0.25 * ac(Math.round(4 * L)), w = Math.exp(-0.5 * (Math.log2(b / 115) / 0.7) ** 2);
    if (v * w > best[0]) best = [v * w, b];
  }
  const sm = e.map((v, i) => v + 0.6 * ((e[i - 1] || 0) + (e[i + 1] || 0)));
  let fit = [-1, best[1], 0];
  const scan = (from, to, step) => { for (let b = from; b <= to; b += step) { const p = 60 * fps / b; for (let o = 0; o < p; o++) { let s = 0, c = 0; for (let x = o; x < F; x += p, c++) s += sm[x | 0]; s /= c; if (s > fit[0]) fit = [s, b, o]; } } };
  scan(best[1] - 1.5, best[1] + 1.5, 0.05); const mid = fit[1]; scan(mid - 0.06, mid + 0.06, 0.01);
  let bpm = fit[1]; if (Math.abs(bpm - Math.round(bpm)) < 0.06) bpm = Math.round(bpm);
  return { bpm: Math.round(bpm * 100) / 100, offset: (fit[2] * hop + n / 2) / sr };
}

// Beat: how strongly kick, snare and cymbal start on each sixteenth of every bar.
function beat(l, r, sr, bpm, offset, fixed, loop) {
  const n = 2048, hop = 256, fft = make(n), win = hann(n), step = 15 / bpm, bar = step * 16, dur = l.length / sr, hz = sr / n;
  const bands = [[35, 110], [170, 420], [1500, 5000], [7000, 14000]].map(b => b.map(f => Math.round(f / hz)));
  const F = Math.floor((l.length - n) / hop), flux = bands.map(() => new Float32Array(F)), prev = new Float32Array(n / 2), re = new Float32Array(n), im = new Float32Array(n);
  for (let f = 0; f < F; f++) {
    for (let i = 0; i < n; i++) { re[i] = (l[f * hop + i] + r[f * hop + i]) / 65536 * win[i]; im[i] = 0; }
    fft(re, im);
    bands.forEach(([a, b], z) => { let s = 0; for (let k = a; k <= b; k++) { const v = Math.hypot(re[k], im[k]), d = v - prev[k]; if (d > 0) s += d; prev[k] = v; } flux[z][f] = s; });
  }
  const near = (z, t) => { const a = Math.max(0, Math.round(((t - step * .42) * sr - n / 2) / hop)), b = Math.min(F - 1, Math.round(((t + step * .42) * sr - n / 2) / hop)); let m = 0; for (let f = a; f <= b; f++) m = Math.max(m, flux[z][f]); return m; };
  const total = Math.floor((dur - offset) / step); if (total < 16) return null;
  const S = Array.from({ length: total }, (_, i) => { const t = offset + i * step, [k, m, u, c] = [0, 1, 2, 3].map(z => near(z, t)); return [k, m, c, u]; });
  // kicks leak into the snare's body and cymbals into its rattle: estimate both and take them out
  const q = (v, f) => { v.sort((a, b) => a - b); return v[Math.floor(v.length * f)] || 0; }, kt = q(S.map(x => x[0]), .94), ct = q(S.map(x => x[2]), .9);
  const leakK = q(S.filter(x => x[0] > kt * .5).map(x => x[1] / x[0]), .3), leakC = q(S.filter(x => x[2] > ct * .15).map(x => x[3] / x[2]), .3);
  const hatU = q(S.filter(x => x[2] > ct * .15).map(x => x[3]), .5); // rattle of an ordinary cymbal stroke
  for (const x of S) x[1] = Math.sqrt(Math.max(0, x[1] - 1.5 * leakK * x[0]) * Math.max(0, x[3] - Math.min(1.3 * hatU, 1.5 * leakC * x[2])));
  for (let z = 0; z < 3; z++) { const v = S.map(x => x[z]).sort((a, b) => a - b), top = v[Math.floor(v.length * .94)] || 0; if (!top && z < 2) return null; for (const x of S) x[z] /= top || 1; }
  let shift = 0;
  if (!fixed) { let best = -1e9; for (let o = 0; o < 16; o += 2) { let v = 0, c = 0; for (let i = o; i + 16 <= total; i += 16, c++) v += S[i + 4][1] + S[i + 12][1] - S[i][1] - S[i + 8][1] + .8 * S[i][0] + .2 * S[i + 8][0] - .5 * S[i + 4][0] - .5 * S[i + 12][0]; if (c && v / c > best + .02) { best = v / c; shift = o; } } }
  const bars = [];
  for (let i = shift; i + 16 <= total; i += 16) {
    const q = S.slice(i, i + 16), b = { c: '', s: '', k: '' };
    q.forEach(([k, s, c]) => { b.k += k > .38 ? 'x' : '.'; b.s += s > .5 ? 'x' : s > .17 && k < .38 ? 'g' : '.'; b.c += c > .2 ? 'x' : '.'; });
    // a real snare rings on: right after a full hit, ask for clearer evidence
    for (let j = 0; j < 16; j++) { const h = j ? b.s[j - 1] === 'x' : i > 0 && S[i - 1][1] > .5; if (!h) continue; const set = (z, v) => b[z] = b[z].slice(0, j) + v + b[z].slice(j + 1); if (b.s[j] === 'g' && q[j][1] < .36) set('s', '.'); if (j % 2 && b.c[j] === 'x' && q[j][2] < .5) set('c', '.'); }
    b.c = [...b.c].map((v, j) => v === 'x' && j % 2 && b.s[j] === 'g' && q[j][2] < .5 ? '.' : v).join('');
    // a ghost needs to stand out from the cymbal alone: compare with this bar's plain cymbal strokes
    const plain = q.filter((x, j) => b.k[j] === '.' && b.s[j] !== 'x' && j % 2 === 0).map(x => x[1]).sort((a, z) => a - z), floor = (plain[plain.length >> 1] || 0) * 1.6;
    b.s = [...b.s].map((v, j) => v === 'g' && q[j][1] < floor ? '.' : v).join('');
    bars.push({ b, t: offset + i * step });
  }
  if (!bars.length) return null;
  const diff = (a, b) => { let d = 0; for (const z of 'ksc') for (let i = 0; i < 16; i++) if (a[z][i] !== b[z][i]) d += z === 'c' ? .5 : 1; return d; }, off = offset + shift * step;
  if (loop) { let first = bars.findIndex(x => x.t > loop[0] - step * 2); if (first < 0) first = bars.length - 1; const count = Math.max(1, Math.min(8, Math.round((loop[1] - loop[0]) / bar))), p = bars.slice(first, first + count); return { bars: p.map(x => x.b), from: Math.max(0, p[0].t), offset: off }; }
  const live = bars.filter(x => /x/.test(x.b.k + x.b.s)); if (!live.length) return null;
  let pick = live[0], low = 1e9; for (const x of live) { let d = 0; for (const y of live) d += Math.min(5, diff(x.b, y.b)); if (d < low) { low = d; pick = x; } }
  return { bars: [pick.b], share: Math.round(100 * live.filter(y => diff(pick.b, y.b) <= 2).length / bars.length), offset: off };
}

onmessage = async ({ data: { job, l, r, sr, ...o } }) => {
  try {
    if (job === 'tempo') postMessage({ done: tempo(l, r, sr) });
    else if (job === 'beat') postMessage({ done: beat(l, r, sr, o.bpm, o.offset, o.fixed, o.loop) });
    else { const s = await split(l, r); postMessage({ done: s }, s.flat().map(a => a.buffer)); }
  } catch (e) { postMessage({ error: String(e && e.message || e) }); }
};
