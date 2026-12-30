const MAD_TO_SD = 1.4826;

function median(a) {
  if (!a.length) return NaN;
  const s = Float64Array.from(a).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mad(a) {
  const m = median(a);
  return median(a.map(v => Math.abs(v - m)));
}

function rollingMedian(values, n) {
  const half = Math.floor(n / 2);
  return values.map((_, i) => {
    const w = values.slice(Math.max(0, i - half), i + half + 1).filter(Number.isFinite);
    return w.length ? median(w) : NaN;
  });
}

// PELT with L2 cost, matching ruptures.Pelt(model="l2", jump=5): breakpoints only on multiples of jump.
function pelt(x, pen, minSize, jump = 5) {
  const n = x.length;
  const c1 = new Float64Array(n + 1), c2 = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) { c1[i + 1] = c1[i] + x[i]; c2[i + 1] = c2[i] + x[i] * x[i]; }
  const cost = (a, b) => { const s = c1[b] - c1[a]; return c2[b] - c2[a] - s * s / (b - a); };
  const F = new Map([[0, 0]]);
  const last = new Map();
  let admissible = [];
  const ind = [];
  for (let k = 0; k < n; k += jump) if (k >= minSize) ind.push(k);
  ind.push(n);
  for (const b of ind) {
    admissible.push(Math.floor((b - minSize) / jump) * jump);
    const vals = admissible.map(t => F.has(t) && b - t >= 1 ? F.get(t) + cost(t, b) + pen : Infinity);
    let best = Infinity, arg = 0;
    vals.forEach((v, i) => { if (v < best) { best = v; arg = admissible[i]; } });
    F.set(b, best); last.set(b, arg);
    admissible = admissible.filter((_, i) => vals[i] <= best + pen);
  }
  const bkps = [];
  for (let t = n; t > 0; t = last.get(t)) bkps.unshift(t);
  return bkps;
}

function segmentLabels(x, cfg) {
  const diffs = x.slice(1).map((v, i) => Math.abs(v - x[i]));
  const sigma = MAD_TO_SD * median(diffs) / Math.SQRT2;
  const minSize = Math.max(2, Math.floor(cfg.minSegmentS / cfg.stepS));
  const bkps = pelt(x, cfg.penaltyScale * Math.log(x.length) * sigma * sigma, minSize);
  const seg = new Int32Array(x.length);
  let a = 0;
  bkps.forEach((b, i) => { seg.fill(i, a, b); a = b; });
  return seg;
}

function normalCdf(z) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp(-z * z / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - p : p;
}

// One-sided Mann-Whitney U (base < rest), normal approximation with tie-averaged ranks.
function mannWhitneyLess(base, rest) {
  const all = [...base.map(v => [v, 0]), ...rest.map(v => [v, 1])].sort((p, q) => p[0] - q[0]);
  const ranks = new Float64Array(all.length);
  for (let i = 0; i < all.length;) {
    let j = i;
    while (j + 1 < all.length && all[j + 1][0] === all[i][0]) j++;
    for (let k = i; k <= j; k++) ranks[k] = (i + j) / 2 + 1;
    i = j + 1;
  }
  let r1 = 0;
  all.forEach((p, i) => { if (p[1] === 0) r1 += ranks[i]; });
  const n1 = base.length, n2 = rest.length;
  const u = r1 - n1 * (n1 + 1) / 2;
  const z = (u - n1 * n2 / 2 + 0.5) / Math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12);
  return normalCdf(z);
}

function analyzeSubject(subj, cfg) {
  const n = subj.t.length;
  const valid = subj.ptp.map(p => p != null && p <= cfg.rejectUv);
  const idx = [...Array(n).keys()].filter(i => valid[i]);
  const logIndex = subj.t.map((_, i) => Math.log((subj.theta[i] + subj.alpha[i]) / subj.beta[i]));
  const masked = logIndex.map((v, i) => valid[i] ? v : NaN);
  const smoothed = rollingMedian(masked, cfg.smoothWindows);

  const segValid = segmentLabels(idx.map(i => logIndex[i]), cfg);
  const segment = new Int32Array(n).fill(-1);
  idx.forEach((i, k) => { segment[i] = segValid[k]; });

  const isBaseline = new Array(n).fill(false);
  const ids = [...new Set(segValid)];
  const med = ids.map(s => median(idx.filter((_, k) => segValid[k] === s).map(i => logIndex[i])));
  const order = ids.map((_, k) => k).sort((p, q) => med[p] - med[q]);
  const target = cfg.baselinePercentile / 100 * idx.length;
  const chosen = new Set();
  let covered = 0;
  for (const k of order) {
    chosen.add(ids[k]);
    covered += segValid.filter(s => s === ids[k]).length;
    if (covered >= target) break;
  }
  idx.forEach((i, k) => { if (chosen.has(segValid[k])) isBaseline[i] = true; });

  const baseVals = idx.filter(i => isBaseline[i]).map(i => logIndex[i]);
  const bMed = median(baseVals), bMad = mad(baseVals);
  const scale = MAD_TO_SD * bMad;
  const z = logIndex.map(v => (v - bMed) / scale);
  const smoothedZ = smoothed.map(v => (v - bMed) / scale);

  const segIds = [...new Set(segValid)].sort((p, q) => p - q);
  const elevated = {};
  for (const s of segIds) elevated[s] = median(idx.filter(i => segment[i] === s).map(i => z[i])) > cfg.zThreshold;
  // Warm-up is only the elevated run the session opens with; later elevated stretches are fatigue episodes.
  const firstAlert = segIds.find(s => !elevated[s]) ?? segIds[segIds.length - 1] + 1;
  const segState = {};
  for (const s of segIds) segState[s] = elevated[s] ? (s < firstAlert ? "warmup" : "fatigued") : "alert";
  const state = new Array(n);
  let prev = null;
  for (let i = 0; i < n; i++) { if (valid[i]) prev = segState[segment[i]]; state[i] = prev; }
  for (let i = n - 1; i >= 0; i--) { if (state[i] === null) state[i] = state[i + 1]; }

  const fatiguedT = subj.t.filter((_, i) => state[i] === "fatigued");
  const episodes = [];
  let epStart = null;
  subj.t.forEach((t, i) => {
    if (state[i] === "fatigued" && epStart === null) epStart = t - cfg.stepS / 2;
    else if (state[i] !== "fatigued" && epStart !== null) { episodes.push([epStart, t - cfg.stepS / 2]); epStart = null; }
  });
  if (epStart !== null) episodes.push([epStart, subj.duration]);
  const warmupT = subj.t.filter((_, i) => state[i] === "warmup");
  // Only non-overlapping windows enter the 1/f test, as in Python (s7_validate.independent_windows).
  const stride = Math.max(1, Math.ceil(cfg.windowS / cfg.stepS));
  const tested = idx.filter(i => i % stride === 0);
  const baseExp = tested.filter(i => isBaseline[i]).map(i => subj.exponent[i]);
  const restExp = tested.filter(i => !isBaseline[i]).map(i => subj.exponent[i]);
  const slopeP = restExp.length && baseExp.length ? mannWhitneyLess(baseExp, restExp) : NaN;

  return {
    logIndex, z, smoothedZ, valid, isBaseline, segment, state,
    profile: {
      baselineMedian: bMed,
      baselineMad: bMad,
      baselineWindows: baseVals.length,
      fatigueOnset: episodes.length ? episodes[0][0] : null,
      episodes,
      recovered: episodes.length > 0 && episodes[episodes.length - 1][1] < subj.duration,
      warmupEnd: warmupT.length ? warmupT[warmupT.length - 1] + cfg.stepS / 2 : null,
      validPct: 100 * idx.length / n,
      fatiguedPct: 100 * fatiguedT.length / n,
      changePoints: Math.max(...segValid),
      baselineExponent: median(baseExp),
      restExponent: median(restExp),
      slopeP,
      // null when the baseline is the whole session: nothing to compare it against, as in Python.
      slopePassed: Number.isFinite(slopeP) ? slopeP < cfg.slopeAlpha : null,
    },
  };
}

if (typeof module !== "undefined") module.exports = { analyzeSubject, pelt, median, mad };
