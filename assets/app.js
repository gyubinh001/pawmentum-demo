/* Pawmentum static demo — browser inference + pages.
 *
 * The trained scikit-learn HistGradientBoosting models were exported to
 * data/model.json by build_export.py.  This file re-implements the exact same
 * features -> bins -> tree traversal -> softmax/sigmoid path (verified against
 * scikit-learn: max |Δp| ≈ 6e-16 on all 3,972 test rows, see verify_report.json).
 * Nothing is sent anywhere: state lives in localStorage.
 */
(function () {
  'use strict';

  const PM = (window.PM = {});
  const scriptEl = document.currentScript;
  PM.root = new URL('../', scriptEl ? scriptEl.src : location.href).href;

  // -------------------------------------------------------------------------
  // small helpers
  // -------------------------------------------------------------------------
  const esc = (s) => String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  PM.esc = esc;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const fmtInt = (n) => Number(n).toLocaleString('en-US');
  const pct = (v, d) => (Number(v) * 100).toFixed(d == null ? 0 : d) + '%';
  const num = (v, d) => Number(v).toFixed(d == null ? 0 : d);
  const signed = (v, d) => (v >= 0 ? '+' : '') + Number(v).toFixed(d);
  // round half away from zero (matches Python's %+.1f on the Flask pages)
  function roundHalfAway(x, d) {
    const f = Math.pow(10, d);
    return (x < 0 ? -1 : 1) * Math.round(Math.abs(x) * f + 1e-9) / f;
  }

  function nowHM() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
  }

  PM.DAILY_COST_RM = 5;

  const cache = {};
  PM.fetchJSON = async function (name) {
    if (cache[name]) return cache[name];
    const res = await fetch(PM.root + 'data/' + name, { cache: 'force-cache' });
    if (!res.ok) throw new Error('Failed to load data/' + name + ' (' + res.status + ')');
    cache[name] = await res.json();
    return cache[name];
  };

  // -------------------------------------------------------------------------
  // model engine
  // -------------------------------------------------------------------------
  const CAT_RAW = ['Type', 'Gender', 'Breed1', 'Breed2', 'Color1', 'Color2', 'Color3',
    'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State'];

  function decodeBitsets(model) {
    if (model._bits) return;
    model._bits = model.bitsets.map((hex) => {
      const a = new Uint32Array(8);
      for (let i = 0; i < 8; i++) a[i] = parseInt(hex.substr(i * 8, 8), 16);
      return a;
    });
  }
  PM.prepareModel = decodeBitsets;

  /** Raw profile dict -> 23-feature row (same as analyze.py FeatureSpec.transform). */
  function featureRow(profile, vocab) {
    const desc = profile.Description == null ? '' : String(profile.Description);
    const name = profile.Name;
    const hasName = (name != null && String(name) !== '' && String(name) !== 'No Name Yet') ? 1 : 0;
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const row = new Array(23);
    for (let i = 0; i < CAT_RAW.length; i++) {
      const c = CAT_RAW[i];
      let k;
      try { k = String(Math.round(Number(profile[c] == null ? 0 : profile[c]))); } catch (e) { k = '0'; }
      const code = vocab[c] && vocab[c][k] ? vocab[c][k] : 0;
      // HGB's internal OrdinalEncoder maps code 1..K -> bin 0..K-1; code 0 = unknown -> missing
      row[i] = code >= 1 ? code - 1 : null;
    }
    row[14] = clamp(Number(profile.Age == null ? 0 : profile.Age), 0, 60);
    row[15] = Math.log1p(Number(profile.Fee == null ? 0 : profile.Fee));
    row[16] = clamp(Number(profile.PhotoAmt == null ? 0 : profile.PhotoAmt), 0, 12);
    row[17] = Number(profile.Quantity == null ? 1 : profile.Quantity);
    row[18] = Number(profile.VideoAmt == null ? 0 : profile.VideoAmt);
    row[19] = Array.from(desc).length;              // Python len(str)
    const tokens = desc.trim() === '' ? [] : desc.trim().split(/\s+/);
    row[20] = tokens.length;
    row[21] = hasName;
    row[22] = desc.length > 0 ? 1 : 0;
    return row;
  }
  PM.featureRow = featureRow;

  function treeValue(tree, row, bits) {
    const feat = tree[0], thr = tree[1], left = tree[2], right = tree[3], val = tree[4], flags = tree[5];
    let idx = 0;
    for (;;) {
      const fl = flags[idx];
      if (fl & 1) return val[idx];
      const x = row[feat[idx]];
      let goLeft;
      if (x === null || x === undefined) {
        goLeft = (fl & 4) !== 0;
      } else if (fl & 2) {
        const bs = bits[thr[idx]];
        goLeft = ((bs[x >> 5] >>> (x & 31)) & 1) === 1;
      } else {
        goLeft = x <= thr[idx];
      }
      idx = goLeft ? left[idx] : right[idx];
    }
  }

  function predictProba(model, row, bits) {
    const K = model.n_classes;
    const nOut = K > 2 ? K : 1;
    const totals = new Array(nOut).fill(0);
    const trees = model.trees;
    for (let ti = 0; ti < trees.length; ti++) {
      totals[K > 2 ? (ti % K) : 0] += treeValue(trees[ti], row, bits);
    }
    if (K > 2) {
      const raw = new Array(K);
      let mx = -Infinity;
      for (let i = 0; i < K; i++) { raw[i] = model.baseline[i] + totals[i]; if (raw[i] > mx) mx = raw[i]; }
      let s = 0;
      const out = new Array(K);
      for (let i = 0; i < K; i++) { out[i] = Math.exp(raw[i] - mx); s += out[i]; }
      for (let i = 0; i < K; i++) out[i] /= s;
      return out;
    }
    const raw = model.baseline[0] + totals[0];
    const p = 1 / (1 + Math.exp(-raw));
    return [1 - p, p];
  }

  /** Exact model output for a raw profile dict. */
  PM.predict = function (profile, model) {
    decodeBitsets(model);
    const row = featureRow(profile, model.vocab);
    const p5 = predictProba(model.clf5, row, model._bits);
    const pl = predictProba(model.long, row, model._bits)[1];
    let wait = 0;
    for (let i = 0; i < 5; i++) wait += p5[i] * model.wait_days[i];
    let pc = 0;
    for (let i = 1; i < 5; i++) if (p5[i] > p5[pc]) pc = i;
    return { p5, p_long: pl, wait_index: wait, pred_class: pc, row };
  };

  /** What-if Fix List — identical logic to app.py what_if(). */
  PM.whatIf = function (profile, model) {
    const base = PM.predict(profile, model);
    const filler = model.fixlist.filler;
    const cands = [];
    if (Number(profile.PhotoAmt || 0) < 10) cands.push(['Add 2 more photos', { PhotoAmt: Math.min(12, Number(profile.PhotoAmt || 0) + 2) }]);
    if (Number(profile.VideoAmt || 0) === 0) cands.push(['Add a short video', { VideoAmt: 1 }]);
    if (Number(profile.Fee || 0) > 0) cands.push(['Set the adoption fee to RM 0', { Fee: 0 }]);
    if (String(profile.Description || '').length < 150) cands.push(['Add a ~240-character description', { Description: filler }]);
    if (['', 'No Name Yet'].indexOf(String(profile.Name == null ? 'No Name Yet' : profile.Name)) >= 0) cands.push(['Give the pet a name', { Name: 'Bella' }]);
    if (Number(profile.Vaccinated == null ? 3 : profile.Vaccinated) !== 1) cands.push(['Mark as vaccinated: Yes', { Vaccinated: 1 }]);
    if (Number(profile.Dewormed == null ? 3 : profile.Dewormed) !== 1) cands.push(['Mark as dewormed: Yes', { Dewormed: 1 }]);
    if (Number(profile.Health == null ? 1 : profile.Health) !== 1) cands.push(['Set health: Healthy', { Health: 1 }]);
    if (Number(profile.MaturitySize == null ? 2 : profile.MaturitySize) !== 2) cands.push(['Change size to Medium', { MaturitySize: 2 }]);
    const out = [];
    cands.forEach(([label, patch]) => {
      const r2 = Object.assign({}, profile, patch);
      const p = PM.predict(r2, model);
      const rawDelta = p.p_long - base.p_long;
      out.push({
        label,
        _raw: rawDelta,
        delta_risk: Math.round(rawDelta * 10000) / 10000,
        delta_wait: Math.round((p.wait_index - base.wait_index) * 10) / 10,
        new_risk: Math.round(p.p_long * 10000) / 10000,
        new_wait: Math.round(p.wait_index * 10) / 10
      });
    });
    out.sort((a, b) => a._raw - b._raw);
    const helpful = out.filter((o) => o._raw < -0.003).slice(0, 4);
    helpful.forEach((o) => delete o._raw);
    return { base, fixes: helpful };
  };

  /** Boop Trust Score = 1 - P(bot) from the exported logistic model. */
  PM.trust = function (telem, model) {
    const b = model.boop;
    let z = b.intercept;
    for (let i = 0; i < b.cols.length; i++) {
      const x = Number(telem[b.cols[i]] == null ? 0 : telem[b.cols[i]]);
      z += b.coef[i] * ((x - b.mean[i]) / b.scale[i]);
    }
    const pBot = 1 / (1 + Math.exp(-z));
    return { p_bot: pBot, trust: 1 - pBot };
  };

  // -------------------------------------------------------------------------
  // labels + state (localStorage)
  // -------------------------------------------------------------------------
  const GENDER = { 1: 'Male', 2: 'Female', 3: 'Mixed group' };
  const MATURITY = { 1: 'Small', 2: 'Medium', 3: 'Large', 4: 'Extra large' };
  const FUR = { 1: 'Short', 2: 'Medium', 3: 'Long' };
  const YESNO = { 1: 'Yes', 2: 'No', 3: 'Not sure' };
  const HEALTH = { 1: 'Healthy', 2: 'Minor injury', 3: 'Serious injury', 4: 'Not sure' };
  PM.SPEED = ['Same day', '1-7 days', '8-30 days', '31-90 days', '91+ days / not adopted'];

  const STATE_KEY = 'pm_state_v1';

  PM.loadState = function (meta) {
    try {
      const raw = localStorage.getItem(STATE_KEY);
      if (raw) {
        const s = JSON.parse(raw);
        if (s && s.v === 1 && s.days && s.boops && Array.isArray(s.txns) && Array.isArray(s.boop_log) && s.custom) {
          if (typeof s.pot_rm !== 'number') s.pot_rm = meta.sponsor_pot_rm;
          return s;
        }
      }
    } catch (e) { /* ignore corrupt state */ }
    return { v: 1, days: {}, boops: {}, txns: [], boop_log: [], pot_rm: meta.sponsor_pot_rm, custom: {}, created: new Date().toISOString() };
  };
  PM.saveState = function (s) {
    try { localStorage.setItem(STATE_KEY, JSON.stringify(s)); } catch (e) { /* private mode / quota */ }
  };
  PM.resetState = function () {
    try {
      localStorage.removeItem(STATE_KEY);
      localStorage.removeItem('pm_boops');
      localStorage.removeItem('pm_first_seen');
    } catch (e) { /* ignore */ }
  };

  // board index (id -> row index) built once
  PM.prepareBoard = function (board, meta) {
    if (board._index) return;
    board._index = {};
    for (let i = 0; i < board.n; i++) board._index[board.id[i]] = i;
    meta._seedMap = {};
    (meta.seed_pets || []).forEach((s) => { meta._seedMap[s.id] = s; });
    meta._photoSet = new Set(meta.photo_ids || []);
  };

  const seedCovered = (meta, id) => (meta._seedMap && meta._seedMap[id] ? meta._seedMap[id].covered : 0);

  PM.petFromBoard = function (i, board, meta, state) {
    const id = board.id[i];
    const wait = board.wait_index[i];
    const b = state.boops[id] || { total: 0, verified: 0 };
    const days = state.days[id] !== undefined ? state.days[id] : seedCovered(meta, id);
    const breed = (meta.labels.breeds[String(board.breed1[i])] || {}).n || 'Mixed Breed';
    const st = meta.labels.states[String(board.state[i])] || String(board.state[i]);
    return {
      id: id,
      name: board.name[i] || 'No Name Yet',
      type: board.type[i],
      age: board.age[i],
      gender: GENDER[board.gender[i]] || '?',
      breed: breed,
      breed_id: board.breed1[i],
      state: st,
      state_id: board.state[i],
      fee: board.fee[i],
      photos: board.photos[i],
      videos: board.videos[i],
      sterilized: YESNO[board.sterilized[i]] || '?',
      vaccinated: YESNO[board.vaccinated[i]] || '?',
      dewormed: YESNO[board.dewormed[i]] || '?',
      maturity: MATURITY[board.maturity[i]] || '?',
      fur: FUR[board.fur[i]] || '?',
      health: HEALTH[board.health[i]] || '?',
      quantity: board.quantity[i],
      p_long: board.p_long[i],
      wait_index: wait,
      pred_class: board.pred_class[i],
      proba: [board.p0[i], board.p1[i], board.p2[i], board.p3[i], board.p4[i]],
      photo: meta._photoSet && meta._photoSet.has(id) ? PM.root + 'pets/' + id + '.jpg' : null,
      days_goal: Math.max(5, Math.round(wait)),
      days_covered: days,
      boops_total: b.total,
      boops_verified: b.verified,
      source: 'starter_test',
      fixlist: []
    };
  };

  PM.getPet = function (id, board, meta, state) {
    if (state.custom[id]) {
      const c = state.custom[id];
      const b = state.boops[id] || { total: 0, verified: 0 };
      return Object.assign({}, c, {
        days_covered: state.days[id] !== undefined ? state.days[id] : 0,
        boops_total: b.total,
        boops_verified: b.verified
      });
    }
    const i = board._index[id];
    if (i === undefined) return null;
    return PM.petFromBoard(i, board, meta, state);
  };

  /** every pet the demo knows: 3,972 board rows + custom pets created in this browser */
  PM.allKnownPets = function (board, meta, state) {
    const ids = board.id.concat(Object.keys(state.custom));
    return ids.map((id) => PM.getPet(id, board, meta, state)).filter(Boolean);
  };

  PM.potAllocation = function (pets, state) {
    const potRm = state.pot_rm;
    const daily = PM.DAILY_COST_RM;
    const potDaysTotal = potRm / daily;
    const weights = {};
    let tot = 0;
    pets.forEach((p) => {
      if (p.boops_verified > 0) {
        const w = p.boops_verified * (0.25 + p.p_long);
        weights[p.id] = w;
        tot += w;
      }
    });
    const alloc = {};
    if (tot > 0) Object.keys(weights).forEach((id) => { alloc[id] = Math.round((weights[id] / tot) * potDaysTotal * 10) / 10; });
    return { potDaysTotal, alloc, weights };
  };

  // -------------------------------------------------------------------------
  // shared UI fragments
  // -------------------------------------------------------------------------
  function speciesLabel(type) { return type === 1 ? 'Dog' : 'Cat'; }
  function speciesEmoji(type) { return type === 1 ? '🐶' : '🐱'; }

  PM.petCard = function (p) {
    const photo = p.photo
      ? '<img src="' + esc(p.photo) + '" alt="' + esc(p.name) + '" loading="lazy">'
      : '<div class="avatar">' + speciesEmoji(p.type) + '</div>';
    const hi = p.p_long >= 0.75 ? ' hi' : '';
    const videoChip = (p.videos && p.videos > 0) ? '<span class="chip ok">video</span>' : '';
    return '<a class="pet-card" href="' + esc(PM.root + 'pet/?id=' + encodeURIComponent(p.id)) + '">' +
      '<div class="pet-photo">' + photo +
      '<span class="risk-pill' + hi + '">' + Math.round(p.p_long * 100) + '% long-wait risk</span></div>' +
      '<div class="pet-body">' +
      '<div class="pet-name"><span>' + esc(p.name) + '</span><span class="small muted">' + speciesLabel(p.type) + '</span></div>' +
      '<div class="pet-meta">' + p.age + ' mo · ' + esc(p.breed) + ' · ' + esc(p.state) + '</div>' +
      '<div class="clock-line"><span>⏱</span><b>' + Math.round(p.wait_index) + ' days</b><span class="small muted">predicted wait</span></div>' +
      '<div class="chips"><span class="chip">photos ' + Math.round(p.photos) + '</span>' + videoChip +
      '<span class="chip' + (p.days_covered > 0 ? ' ok' : '') + '">' + p.days_covered + ' / ' + p.days_goal + ' days covered</span></div>' +
      '</div></a>';
  };

  function probRows(proba, predClass, compact) {
    let h = '';
    for (let i = 0; i < 5; i++) {
      const w = Math.round(proba[i] * 1000) / 10;
      h += '<div class="prob-row"' + (compact ? ' style="grid-template-columns: 104px 1fr 52px"' : '') + '>' +
        '<span' + (compact ? ' class="small"' : '') + '>' + PM.SPEED[i] + '</span>' +
        '<div class="prob-track"><div class="prob-fill' + (i === predClass ? ' top' : '') + '" style="width:' + w + '%"></div></div>' +
        '<span class="prob-num' + (compact ? ' small' : '') + '">' + (proba[i] * 100).toFixed(1) + '%</span></div>';
    }
    return h;
  }

  PM.footerReset = function (meta) {
    const btn = document.getElementById('reset-demo');
    if (!btn) return;
    btn.addEventListener('click', () => {
      PM.resetState();
      location.reload();
    });
  };

  // -------------------------------------------------------------------------
  // page: home
  // -------------------------------------------------------------------------
  async function pageHome() {
    const [meta, model, board] = await Promise.all([PM.fetchJSON('meta.json'), PM.fetchJSON('model.json'), PM.fetchJSON('board.json')]);
    PM.prepareBoard(board, meta);
    PM.footerReset(meta);
    const state = PM.loadState(meta);
    const d = meta.profile.adoption;
    const m = meta.metrics;
    const pets = [0, 1, 2].map((i) => PM.petFromBoard(i, board, meta, state));
    const h = pets[0];

    $('#home-hero-card').innerHTML =
      '<div>' + (h.photo
        ? '<img src="' + esc(h.photo) + '" alt="' + esc(h.name) + '" style="width:96px;height:96px;border-radius:18px;object-fit:cover">'
        : '<div style="width:96px;height:96px;border-radius:18px;background:linear-gradient(135deg,#E6F2ED,#FBEEDC);display:flex;align-items:center;justify-content:center;font-size:44px">' + speciesEmoji(h.type) + '</div>') + '</div>' +
      '<div><div class="hc-name">' + esc(h.name) + ' <span class="small muted">· ' + speciesLabel(h.type) + ' · ' + h.age + ' mo · ' + esc(h.state) + '</span></div>' +
      '<div class="hc-sub">predicted wait clock</div>' +
      '<div class="hc-clock">' + Math.round(h.wait_index) + ' days · ' + Math.round(h.p_long * 100) + '% long-wait risk</div>' +
      '<div class="hc-sub">' + h.days_covered + ' of ' + h.days_goal + ' days covered · a real unlabelled profile from the starter dataset\'s test split — the model has never seen its outcome.</div></div>';
    $('#home-hero-card').href = PM.root + 'pet/?id=' + encodeURIComponent(h.id);

    $('#home-stats').innerHTML =
      '<div class="stat"><div class="num">' + fmtInt(d.train_rows) + '</div><div class="lab">PetFinder.my profiles analysed</div></div>' +
      '<div class="stat"><div class="num">' + (d.long_wait_ge3_share * 100).toFixed(1) + '%</div><div class="lab">waited 31+ days (actual label)</div></div>' +
      '<div class="stat"><div class="num">' + Number(m.adoption.longwait_groupcv.roc_auc).toFixed(3) + '</div><div class="lab">AUC · long-wait head · rescuer-group CV</div></div>' +
      '<div class="stat"><div class="num">$0</div><div class="lab">hosting + inference / 1,000 users</div></div>';

    $('#home-longest').innerHTML = pets.map(PM.petCard).join('');
  }

  // -------------------------------------------------------------------------
  // page: analyze
  // -------------------------------------------------------------------------
  const FORM_TO_ROW = function (f) {
    return {
      Name: (f.name || '').trim() || 'No Name Yet',
      Type: parseInt(f.type || 1, 10),
      Age: parseInt(f.age || 12, 10),
      Breed1: parseInt(f.breed1 || 307, 10),
      Breed2: parseInt(f.breed2 || 0, 10),
      Gender: parseInt(f.gender || 2, 10),
      Color1: parseInt(f.color1 || 1, 10),
      Color2: 0,
      Color3: 0,
      MaturitySize: parseInt(f.maturity || 2, 10),
      FurLength: parseInt(f.fur || 1, 10),
      Vaccinated: parseInt(f.vaccinated || 2, 10),
      Dewormed: parseInt(f.dewormed || 2, 10),
      Sterilized: parseInt(f.sterilized || 2, 10),
      Health: parseInt(f.health || 1, 10),
      Quantity: parseInt(f.quantity || 1, 10),
      Fee: Number(f.fee || 0),
      State: parseInt(f.state || 41326, 10),
      VideoAmt: parseInt(f.video_amt || 0, 10),
      PhotoAmt: Number(f.photo_amt || 2),
      Description: (f.description || '').trim()
    };
  };

  async function pageAnalyze() {
    const [meta, model] = await Promise.all([PM.fetchJSON('meta.json'), PM.fetchJSON('model.json')]);
    PM.footerReset(meta);
    PM.prepareModel(model);
    const state = PM.loadState(meta);
    const labels = meta.labels;

    const breedOptions = (selected) => {
      const dogs = [], cats = [];
      Object.keys(labels.breeds).forEach((id) => {
        const b = labels.breeds[id];
        const opt = '<option value="' + id + '"' + (String(selected) === String(id) ? ' selected' : '') + '>' + esc(b.n) + '</option>';
        (b.t === 1 ? dogs : cats).push(opt);
      });
      return '<optgroup label="Dog breeds">' + dogs.join('') + '</optgroup><optgroup label="Cat breeds">' + cats.join('') + '</optgroup>';
    };
    const breedOptions2 = () => '<option value="0">— none —</option>' + breedOptions(-1);
    const stateOptions = (selected) => Object.keys(labels.states).map((id) =>
      '<option value="' + id + '"' + (String(selected) === String(id) ? ' selected' : '') + '>' + esc(labels.states[id]) + '</option>').join('');
    const colorOptions = (selected) => Object.keys(labels.colors).map((id) =>
      '<option value="' + id + '"' + (String(selected) === String(id) ? ' selected' : '') + '>' + esc(labels.colors[id]) + '</option>').join('');

    const ex = meta.demo_example;
    const form = $('#analyze-form');
    form.querySelector('#breed1').innerHTML = breedOptions(ex.breed1);
    form.querySelector('#breed2').innerHTML = breedOptions2();
    form.querySelector('#state').innerHTML = stateOptions(ex.state);
    form.querySelector('#color1').innerHTML = colorOptions(ex.color1);

    const formView = $('#analyze-form-view');
    const resultView = $('#analyze-result-view');

    function renderResult(profile, base, fixes) {
      const name = profile.Name;
      const typeLabel = profile.Type === 1 ? 'Dog' : 'Cat';
      const breedName = (labels.breeds[String(profile.Breed1)] || {}).n || 'Mixed Breed';
      const stateName = labels.states[String(profile.State)] || String(profile.State);
      const riskPct = Math.round(base.p_long * 100);
      let fixHtml = '';
      if (fixes.length) {
        fixHtml = '<p class="small muted">If this listing changed, the model predicts (associations, <b>not</b> causal guarantees):</p>' +
          fixes.map((f) =>
            '<div class="fix-row"><div><b>' + esc(f.label) + '</b><br>' +
            '<span class="small muted">risk ' + Math.round(f.new_risk * 100) + '% · wait ' + Math.round(f.new_wait) + 'd</span></div>' +
            '<div style="text-align:right;white-space:nowrap"><b style="color:var(--green)">' + signed(roundHalfAway(f.delta_risk * 100, 1), 1) + ' pp</b><br>' +
            '<span class="small muted">' + signed(roundHalfAway(f.delta_wait, 0), 0) + ' days</span></div></div>').join('');
      } else {
        fixHtml = '<p class="small muted">No simple listing change moves the clock much for this profile in the model.</p>';
      }

      $('#analyze-result').innerHTML =
        '<section class="hero" style="padding-bottom:6px">' +
        '<span class="eyebrow">Wait Clock result</span>' +
        '<h1>' + esc(name) + '\'s Wait Clock</h1>' +
        '<p class="lede small muted" style="margin-top:-4px">' + typeLabel + ' · ' + esc(breedName) + ' · ' + profile.Age + ' months · ' + esc(stateName) + '</p>' +
        '</section>' +
        '<div class="grid-2-1">' +
        '<div class="panel">' +
        '<div class="ring-wrap">' +
        '<div class="ring risk" style="--p:' + riskPct + '; --size:168px"><div class="ring-in"><div class="ring-num">' + riskPct + '%</div><div class="ring-lab">long-wait risk<br>(31+ days)</div></div></div>' +
        '<div style="flex:1">' +
        '<div class="bignums">' +
        '<div class="bignum"><div class="v">' + Math.round(base.wait_index) + '</div><div class="l">expected wait · days</div></div>' +
        '<div class="bignum coral"><div class="v" style="font-size:22px">' + PM.SPEED[base.pred_class] + '</div><div class="l">most likely window</div></div>' +
        '</div>' +
        '<p class="small muted" style="margin-top:12px">Wait index = probability-weighted midpoints of the 5 AdoptionSpeed classes (same day 0 · 1–7d 4 · 8–30d 19 · 31–90d 60 · 91+d 120). It is an estimate with a wide band — use it to prioritise, not to promise.</p>' +
        '</div></div>' +
        '<hr class="sep"><h3>Where the model\'s probability sits</h3>' + probRows(base.p5, base.pred_class) +
        '</div>' +
        '<div>' +
        '<div class="panel"><h3>🛠 The Fix List</h3>' + fixHtml + '</div>' +
        '<div class="panel"><h3>Put ' + esc(name) + ' on the board</h3>' +
        '<p class="small muted">Starts a live Wait Clock page with a “Cover a day” button and a boop counter.</p>' +
        '<button class="btn btn-primary" type="button" id="start-clock-btn" style="width:100%;justify-content:center">Start ' + esc(name) + '\'s clock →</button>' +
        '<button class="btn btn-ghost btn-sm" type="button" id="analyze-again-btn" style="margin-top:10px">← Analyze another pet</button>' +
        '</div></div></div>';

      $('#start-clock-btn').addEventListener('click', () => {
        const bytes = new Uint8Array(4);
        (window.crypto || window.msCrypto).getRandomValues(bytes);
        const cid = 'custom-' + Array.from(bytes).map((b) => b.toString(16).padStart(2, '0')).join('');
        const pet = {
          id: cid,
          name: name,
          type: profile.Type,
          age: profile.Age,
          gender: GENDER[profile.Gender] || '?',
          breed: breedName,
          breed_id: profile.Breed1,
          state: stateName,
          state_id: profile.State,
          fee: profile.Fee,
          photos: profile.PhotoAmt,
          videos: profile.VideoAmt,
          sterilized: YESNO[profile.Sterilized] || '?',
          vaccinated: YESNO[profile.Vaccinated] || '?',
          dewormed: YESNO[profile.Dewormed] || '?',
          maturity: MATURITY[profile.MaturitySize] || '?',
          fur: FUR[profile.FurLength] || '?',
          health: HEALTH[profile.Health] || '?',
          quantity: profile.Quantity,
          p_long: Math.round(base.p_long * 10000) / 10000,
          wait_index: Math.round(base.wait_index * 10) / 10,
          pred_class: base.pred_class,
          proba: base.p5.map((v) => Math.round(v * 10000) / 10000),
          photo: null,
          days_goal: Math.max(5, Math.round(base.wait_index)),
          source: 'analyzer',
          created_at: new Date().toISOString(),
          fixlist: fixes,
          desc_len: profile.Description.length
        };
        state.custom[cid] = pet;
        state.days[cid] = 0;
        PM.saveState(state);
        location.href = PM.root + 'pet/?id=' + encodeURIComponent(cid);
      });
      $('#analyze-again-btn').addEventListener('click', () => {
        resultView.classList.add('hidden');
        formView.classList.remove('hidden');
        window.scrollTo(0, 0);
      });
      resultView.classList.remove('hidden');
      formView.classList.add('hidden');
      window.scrollTo(0, 0);
    }

    form.addEventListener('submit', (ev) => {
      ev.preventDefault();
      const f = {};
      new FormData(form).forEach((v, k) => { f[k] = v; });
      const profile = FORM_TO_ROW(f);
      const { base, fixes } = PM.whatIf(profile, model);
      renderResult(profile, base, fixes);
    });
  }

  // -------------------------------------------------------------------------
  // page: board
  // -------------------------------------------------------------------------
  async function pageBoard() {
    const [meta, board] = await Promise.all([PM.fetchJSON('meta.json'), PM.fetchJSON('board.json')]);
    PM.prepareBoard(board, meta);
    PM.footerReset(meta);
    const state = PM.loadState(meta);

    const PAGE_SIZE = 24;
    let species = 'all', query = '', pageNo = 1;
    const grid = $('#board-grid');
    const info = $('#board-info');
    const pager = $('#board-pager');

    const nDog = board.type.reduce((a, t) => a + (t === 1 ? 1 : 0), 0);
    const nCat = board.n - nDog;

    function filtered() {
      const q = query.trim().toLowerCase();
      const out = [];
      for (let i = 0; i < board.n; i++) {
        if (species === 'dog' && board.type[i] !== 1) continue;
        if (species === 'cat' && board.type[i] !== 2) continue;
        if (q) {
          const breed = (meta.labels.breeds[String(board.breed1[i])] || {}).n || '';
          const st = meta.labels.states[String(board.state[i])] || '';
          const hay = (board.name[i] + ' ' + breed + ' ' + st + ' ' + board.id[i]).toLowerCase();
          if (hay.indexOf(q) < 0) continue;
        }
        out.push(i);
      }
      return out;
    }

    function render() {
      const rows = filtered();
      const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
      if (pageNo > pages) pageNo = pages;
      if (pageNo < 1) pageNo = 1;
      const start = (pageNo - 1) * PAGE_SIZE;
      const slice = rows.slice(start, start + PAGE_SIZE);
      grid.innerHTML = slice.map((i) => PM.petCard(PM.petFromBoard(i, board, meta, state))).join('') ||
        '<p class="muted">No pets match this filter.</p>';
      info.textContent = 'Showing ' + (rows.length ? (start + 1) + '–' + (start + slice.length) : 0) + ' of ' + fmtInt(rows.length) +
        ' scored test profiles (' + fmtInt(board.n) + ' total · ' + fmtInt(nDog) + ' dogs · ' + fmtInt(nCat) + ' cats). ' +
        'Every score is produced in your browser by the exported model — identical to the notebook.';
      pager.innerHTML =
        '<button class="btn btn-ghost btn-sm pill-btn" type="button" id="prev-page"' + (pageNo <= 1 ? ' disabled' : '') + '>← Prev</button>' +
        '<span class="page-info">Page ' + pageNo + ' of ' + pages + '</span>' +
        '<button class="btn btn-ghost btn-sm pill-btn" type="button" id="next-page"' + (pageNo >= pages ? ' disabled' : '') + '>Next →</button>';
      const prev = document.getElementById('prev-page'), next = document.getElementById('next-page');
      if (prev) prev.addEventListener('click', () => { pageNo -= 1; render(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
      if (next) next.addEventListener('click', () => { pageNo += 1; render(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
      $$('#board-filters .btn').forEach((b) => {
        b.classList.toggle('btn-primary', b.dataset.species === species);
        b.classList.toggle('btn-ghost', b.dataset.species !== species);
      });
    }

    $$('#board-filters .btn').forEach((b) => b.addEventListener('click', () => { species = b.dataset.species; pageNo = 1; render(); }));
    const search = document.getElementById('board-search');
    search.addEventListener('input', () => { query = search.value; pageNo = 1; render(); });
    render();
  }

  // -------------------------------------------------------------------------
  // page: pet
  // -------------------------------------------------------------------------
  function boopsLastHour() {
    try {
      const arr = JSON.parse(localStorage.getItem('pm_boops') || '[]');
      const now = Date.now();
      return arr.filter((t) => now - t < 3600e3).length;
    } catch (e) { return 0; }
  }
  function markBoop() {
    try {
      const arr = JSON.parse(localStorage.getItem('pm_boops') || '[]');
      arr.push(Date.now());
      localStorage.setItem('pm_boops', JSON.stringify(arr.slice(-50)));
    } catch (e) { /* ignore */ }
  }
  function interBoopSec() {
    try {
      const arr = JSON.parse(localStorage.getItem('pm_boops') || '[]');
      if (!arr.length) return 3600;
      return Math.max(1, (Date.now() - arr[arr.length - 1]) / 1000);
    } catch (e) { return 3600; }
  }
  function accountAgeDays() {
    try {
      let first = localStorage.getItem('pm_first_seen');
      if (!first) { first = String(Date.now()); localStorage.setItem('pm_first_seen', first); }
      return Math.max(45, (Date.now() - Number(first)) / 86400e3);
    } catch (e) { return 45; }
  }

  async function pagePet() {
    const [meta, model, board] = await Promise.all([PM.fetchJSON('meta.json'), PM.fetchJSON('model.json'), PM.fetchJSON('board.json')]);
    PM.prepareBoard(board, meta);
    PM.footerReset(meta);
    PM.prepareModel(model);
    const state = PM.loadState(meta);

    const params = new URLSearchParams(location.search);
    const id = params.get('id') || '';
    const root = document.getElementById('pet-root');
    const toasts = [];

    // telemetry counters (same as templates/pet.html)
    const t0 = performance.now();
    let pointerMoves = 0, scrollEvents = 0;
    window.addEventListener('mousemove', () => { pointerMoves += 1; }, { passive: true });
    window.addEventListener('touchmove', () => { pointerMoves += 1; }, { passive: true });
    window.addEventListener('scroll', () => { scrollEvents += 1; }, { passive: true });

    const pet = PM.getPet(id, board, meta, state);
    if (!pet) {
      root.innerHTML = '<div class="panel"><h3>Pet not found</h3><p class="small muted">No pet with id <span class="kbd">' + esc(id) + '</span> in this demo. ' +
        'Custom pets live in this browser\'s localStorage — if you cleared site data, start a new clock.</p>' +
        '<a class="btn btn-primary btn-sm" href="' + PM.root + 'board/">See the Wait List</a></div>';
      return;
    }

    function humanTelemetry() {
      return {
        dwell_ms: Math.round(performance.now() + 1500),
        pointer_moves: pointerMoves,
        inter_boop_sec: interBoopSec(),
        account_age_days: accountAgeDays(),
        boops_last_hour: boopsLastHour(),
        headless_flag: navigator.webdriver ? 1 : 0,
        rhythm_regularity: 0.35,
        verified_share_link: params.has('ref') ? 1 : 0,
        scroll_events: scrollEvents,
        extra_taps: 1,
        source: 'web'
      };
    }
    function botTelemetry() {
      return {
        dwell_ms: 140, pointer_moves: 1, inter_boop_sec: 0.4, account_age_days: 0.2,
        boops_last_hour: 47, headless_flag: 1, rhythm_regularity: 0.92,
        verified_share_link: 0, scroll_events: 0, extra_taps: 1, source: 'bot-sim'
      };
    }

    function doBoop(telem, label) {
      const { trust } = PM.trust(telem, model);
      const r4 = Math.round(trust * 10000) / 10000;
      const accepted = r4 >= 0.5;
      const b = state.boops[id] || { total: 0, verified: 0 };
      b.total += 1;
      if (accepted) { b.verified += 1; markBoop(); }
      state.boops[id] = b;
      state.boop_log.push({ ts: nowHM(), pet_id: id, trust: r4, accepted: accepted, source: telem.source || 'web' });
      if (state.boop_log.length > 300) state.boop_log = state.boop_log.slice(-300);
      PM.saveState(state);
      const msg = accepted ? 'Verified human boop counted 🐾' : 'Bot-like signature — boop rejected 🚫';
      toasts.push({ ok: accepted, text: label + ': ' + msg + '  (trust ' + r4.toFixed(2) + ' → verified ' + b.verified + '/' + b.total + ')' });
      render();
    }

    function coverDays(days) {
      const cur = state.days[id] !== undefined ? state.days[id] : (pet.source === 'starter_test' ? seedCovered(meta, id) : 0);
      state.days[id] = cur + days;
      state.txns.push({ ts: nowHM(), pet_id: id, days: days, amount: days * PM.DAILY_COST_RM, kind: 'cover-a-day (simulated)' });
      PM.saveState(state);
      render();
    }

    function render() {
      const p = PM.getPet(id, board, meta, state);
      const pctCov = p.days_goal > 0 ? Math.min(100, Math.max(0, (p.days_covered / p.days_goal) * 100)) : 0;
      const txns = state.txns.filter((t) => t.pet_id === id).slice(-8).reverse();
      const boops = state.boop_log.filter((b) => b.pet_id === id).slice(-8).reverse();
      const petsAll = { boops_verified: p.boops_verified };
      // allocation share for this pet (uses all pets that have verified boops)
      const allocState = Object.keys(state.boops).map((pid) => ({
        id: pid,
        boops_verified: state.boops[pid].verified,
        p_long: (PM.getPet(pid, board, meta, state) || { p_long: 0 }).p_long
      }));
      const { alloc } = PM.potAllocation(allocState, state);
      const share = alloc[id] || 0;
      const photoHtml = p.photo
        ? '<img src="' + esc(p.photo) + '" alt="' + esc(p.name) + '" class="pet-hero-photo" style="width:220px;height:220px;object-fit:cover;border-radius:18px;border:1px solid var(--line)">'
        : '<div class="avatar-lg">' + speciesEmoji(p.type) + '</div>';

      const txnHtml = txns.length
        ? '<ul class="log-list">' + txns.map((t) => '<li><span>' + esc(t.ts) + ' · ' + t.days + ' day(s)</span><span>RM ' + Math.round(t.amount) + ' · simulated</span></li>').join('') + '</ul>'
        : '<p class="small muted">No day covered yet.</p>';
      const boopHtml = boops.length
        ? '<ul class="log-list">' + boops.map((b) => '<li><span>' + esc(b.ts) + ' · trust ' + Number(b.trust).toFixed(2) + (b.source === 'bot-sim' ? ' · bot-sim' : '') + '</span>' +
            '<span class="chip ' + (b.accepted ? 'ok' : 'warn') + '">' + (b.accepted ? 'counted' : 'rejected') + '</span></li>').join('') + '</ul>'
        : '<p class="small muted">No boops yet. Verified boops: ' + p.boops_verified + '.</p>';

      const fixHtml = (p.fixlist && p.fixlist.length)
        ? '<div class="panel"><h3>🛠 Fix List (from the analyzer)</h3>' +
          p.fixlist.map((f) => '<div class="fix-row"><span class="small"><b>' + esc(f.label) + '</b></span>' +
            '<span class="small" style="white-space:nowrap;color:var(--green)">' + signed(roundHalfAway(f.delta_risk * 100, 1), 1) + ' pp · ' + signed(roundHalfAway(f.delta_wait, 0), 0) + 'd</span></div>').join('') +
          '<p class="small muted" style="margin-top:8px">Model associations from 14,993 listings — not causal guarantees.</p></div>'
        : '';

      const msg = p.days_covered === 0 ? 'Nobody has covered a day yet — this clock is open.'
        : (p.days_covered < p.days_goal ? 'The community has covered ' + p.days_covered + ' of the ' + p.days_goal + ' predicted wait days.'
          : 'This clock is covered 🎉 — extra days roll into the next long clock.');

      const shareUrl = location.origin + location.pathname + '?id=' + encodeURIComponent(p.id) + '&ref=share';

      root.innerHTML =
        '<p class="small" style="margin-top:18px"><a href="' + PM.root + 'board/">← The Wait List</a></p>' +
        '<div class="grid-2-1"><div>' +
        '<div class="panel">' +
        '<div style="display:flex;gap:20px;flex-wrap:wrap">' +
        '<div style="flex:0 0 220px">' + photoHtml +
        '<div class="small muted" style="margin-top:8px">' +
        (p.source === 'starter_test' ? 'PetFinder.my starter dataset · test split (photo: dataset)' : 'profile added via the analyzer') + '</div></div>' +
        '<div style="flex:1;min-width:240px">' +
        '<h1 style="margin-bottom:2px">' + esc(p.name) + '</h1>' +
        '<div class="chips" style="margin-bottom:10px">' +
        '<span class="chip">' + speciesLabel(p.type) + '</span>' +
        '<span class="chip">' + p.age + ' months</span>' +
        '<span class="chip">' + esc(p.gender) + '</span>' +
        '<span class="chip">' + esc(p.breed) + '</span>' +
        '<span class="chip">' + esc(p.state) + '</span>' +
        '<span class="chip">photos ' + Math.round(p.photos) + '</span>' +
        ((p.videos && p.videos > 0) ? '<span class="chip ok">video</span>' : '') +
        '<span class="chip">fee RM ' + Math.round(p.fee) + '</span>' +
        '<span class="chip">vaccinated: ' + esc(p.vaccinated) + '</span>' +
        '<span class="chip">dewormed: ' + esc(p.dewormed) + '</span>' +
        '<span class="chip">sterilized: ' + esc(p.sterilized) + '</span>' +
        '<span class="chip">health: ' + esc(p.health) + '</span>' +
        '<span class="chip">' + esc(p.maturity) + ' · ' + esc(p.fur) + ' fur</span>' +
        '</div>' +
        '<div class="ring-wrap">' +
        '<div class="ring" style="--p:' + pctCov.toFixed(1) + '; --size:156px"><div class="ring-in"><div class="ring-num">' + p.days_covered + '</div><div class="ring-lab">of ' + p.days_goal + ' days<br>covered</div></div></div>' +
        '<div><div class="bignums" style="grid-template-columns:1fr 1fr">' +
        '<div class="bignum coral"><div class="v">' + Math.round(p.p_long * 100) + '%</div><div class="l">long-wait risk</div></div>' +
        '<div class="bignum"><div class="v">' + Math.round(p.wait_index) + 'd</div><div class="l">expected wait · goal set by the model</div></div>' +
        '</div>' +
        '<p class="small muted" style="margin:10px 0 0">' + msg + '</p>' +
        '</div></div></div></div>' +
        '<hr class="sep">' +
        '<div class="cta-row" style="margin-top:0">' +
        '<button class="btn btn-coral" type="button" id="cover-1">Cover 1 day · RM ' + PM.DAILY_COST_RM + ' <span class="small" style="opacity:.8">(simulated)</span></button>' +
        '<button class="btn btn-ghost" type="button" id="cover-7">Cover 7 days · RM ' + (PM.DAILY_COST_RM * 7) + ' (simulated)</button>' +
        '<button class="btn btn-primary" id="boop-btn" type="button">🐾 Boop — free</button>' +
        '<button class="btn btn-ghost btn-sm" id="bot-btn" type="button" title="sends a scripted, bot-like telemetry payload">Try a bot-like boop</button>' +
        '</div>' +
        '<div class="toast-area" id="toast-area">' +
        '<div class="small muted" id="trust-hint">A boop is a free daily tap. Our Trust Score reads browser telemetry (dwell time, pointer moves, cadence) to send bot-like boops to the sponsor report instead of the pot.</div>' +
        toasts.map((t) => '<div class="toast ' + (t.ok ? 'ok' : 'bad') + '">' + esc(t.text) + '</div>').join('') +
        '</div></div>' +

        '<div class="panel" id="impact"><h3>Recent impact</h3><div class="grid-2">' +
        '<div><b class="small">Covered days</b>' + txnHtml + '</div>' +
        '<div><b class="small">Boops (last 8)</b>' + boopHtml +
        '<p class="small muted">Boop Pot share (simulated): <b>' + Number(share).toFixed(1) + ' days</b>.</p></div>' +
        '</div></div>' +

        '<div class="panel"><h3>Share this clock</h3>' +
        '<p class="small muted">A share link carries <span class="kbd">?ref=share</span> — boops arriving from a shared link are marked as verified-link traffic by the Trust Score.</p>' +
        '<div class="share-box"><input id="share-url" type="text" readonly value="' + esc(shareUrl) + '">' +
        '<button class="btn btn-ghost btn-sm" type="button" id="copy-btn">Copy</button></div></div>' +
        '</div>' +

        '<div>' +
        '<div class="panel"><h3>What the model sees</h3>' + probRows(p.proba, p.pred_class, true) +
        '<p class="small muted" style="margin-top:10px">The same HistGradientBoosting model scored this profile. Validation: rescuer-grouped 5-fold CV, AUC ' +
        Number(meta.metrics.adoption.longwait_groupcv.roc_auc).toFixed(3) + ' on the long-wait head, calibrated (see Method).</p>' +
        '<a class="small" href="' + PM.root + 'method/">Model card &amp; validation →</a></div>' +
        fixHtml +
        '<div class="panel"><h3>How the money flows</h3>' +
        '<p class="small">Cover a day (RM 5) → 100% to the rescuer / shelter holding ' + esc(p.name) + ' (simulated checkout in this demo).<br>' +
        'Sponsors fund the Boop Pot → verified boops become extra days, allocated to the longest predicted clocks.<br>' +
        'PetFinder.my takes 0% on donations.</p></div>' +
        '</div></div>';

      document.getElementById('cover-1').addEventListener('click', () => coverDays(1));
      document.getElementById('cover-7').addEventListener('click', () => coverDays(7));
      document.getElementById('boop-btn').addEventListener('click', () => doBoop(humanTelemetry(), 'Your boop'));
      document.getElementById('bot-btn').addEventListener('click', () => doBoop(botTelemetry(), 'Scripted bot boop'));
      document.getElementById('copy-btn').addEventListener('click', () => {
        const inp = document.getElementById('share-url');
        inp.select();
        if (navigator.clipboard) navigator.clipboard.writeText(inp.value).catch(() => {});
        document.getElementById('copy-btn').textContent = 'Copied ✓';
        setTimeout(() => { const b = document.getElementById('copy-btn'); if (b) b.textContent = 'Copy'; }, 1500);
      });
    }

    render();
  }

  // -------------------------------------------------------------------------
  // page: sponsor
  // -------------------------------------------------------------------------
  async function pageSponsor() {
    const [meta, model, board] = await Promise.all([PM.fetchJSON('meta.json'), PM.fetchJSON('model.json'), PM.fetchJSON('board.json')]);
    PM.prepareBoard(board, meta);
    PM.footerReset(meta);
    PM.prepareModel(model);
    const state = PM.loadState(meta);

    function render() {
      const pets = PM.allKnownPets(board, meta, state);
      const { potDaysTotal, alloc } = PM.potAllocation(pets, state);
      let totTotal = 0, totVerified = 0;
      pets.forEach((p) => { totTotal += p.boops_total; totVerified += p.boops_verified; });
      const rejected = totTotal - totVerified;
      const rows = pets.filter((p) => p.boops_total > 0 || alloc[p.id] !== undefined)
        .map((p) => ({ pet: p, boops_total: p.boops_total, boops_verified: p.boops_verified, pot_days: alloc[p.id] || 0 }))
        .sort((a, b) => (b.pot_days - a.pot_days) || (b.boops_verified - a.boops_verified));

      const bm = meta.metrics.boop_trust;
      const rowsHtml = rows.length
        ? '<div class="table-scroll"><table class="tbl" id="alloc-table">' +
          '<tr><th>Pet</th><th class="num-right">Boops (verified / all)</th><th class="num-right">Long-wait risk</th><th class="num-right">Pot days</th></tr>' +
          rows.map((r) => '<tr><td><a href="' + PM.root + 'pet/?id=' + encodeURIComponent(r.pet.id) + '"><b>' + esc(r.pet.name) + '</b></a> ' +
            '<span class="small muted">· ' + speciesLabel(r.pet.type) + ' · ' + esc(r.pet.state) + '</span></td>' +
            '<td class="num-right">' + r.boops_verified + ' / ' + r.boops_total + '</td>' +
            '<td class="num-right">' + Math.round(r.pet.p_long * 100) + '%</td>' +
            '<td class="num-right"><b>' + Number(r.pot_days).toFixed(1) + '</b></td></tr>').join('') +
          '</table></div>'
        : '<p class="small muted">No boops yet — open a pet and tap “Boop — free” (or simulate a bot wave above).</p>';

      const log = state.boop_log.slice(-60).reverse();
      const nameOf = (pid) => {
        const p = PM.getPet(pid, board, meta, state);
        return p ? p.name : pid;
      };
      const logHtml = log.length
        ? '<div class="table-scroll"><table class="tbl" id="booplog-table"><tr><th>Time</th><th>Pet</th><th class="num-right">Trust</th><th>Result</th><th>Source</th></tr>' +
          log.map((b) => '<tr><td>' + esc(b.ts) + '</td><td>' + esc(nameOf(b.pet_id)) + '</td>' +
            '<td class="num-right">' + Number(b.trust).toFixed(3) + '</td>' +
            '<td><span class="chip ' + (b.accepted ? 'ok' : 'warn') + '">' + (b.accepted ? 'counted' : 'rejected') + '</span></td>' +
            '<td class="small muted">' + esc(b.source) + '</td></tr>').join('') + '</table></div>'
        : '<p class="small muted">No boop events yet.</p>';

      $('#sponsor-root').innerHTML =
        '<div class="grid-3">' +
        '<div class="panel" id="pot"><div class="small muted">THIS WEEK\'S BOOP POT (simulated)</div>' +
        '<div style="font-size:38px;font-weight:800;color:var(--green)" id="stat-pot">RM ' + Math.round(state.pot_rm) + '</div>' +
        '<div class="small muted">≈ ' + Number(potDaysTotal).toFixed(1) + ' days of care at RM ' + PM.DAILY_COST_RM + '/day</div>' +
        '<div class="small" style="margin-top:6px">Sponsor: ' + esc(meta.sponsor_name) + '</div>' +
        '<button class="btn btn-coral btn-sm" type="button" id="add-pot" style="margin-top:10px">+ RM 100 (simulated)</button></div>' +
        '<div class="panel"><div class="small muted">VERIFIED BOOPS</div>' +
        '<div style="font-size:38px;font-weight:800;color:var(--green)" id="stat-verified">' + totVerified + '</div>' +
        '<div class="small muted">of ' + totTotal + ' tap attempts</div></div>' +
        '<div class="panel"><div class="small muted">REJECTED AS BOT-LIKE</div>' +
        '<div style="font-size:38px;font-weight:800;color:var(--coral)" id="stat-rejected">' + rejected + '</div>' +
        '<div class="small muted">never counted against the pot</div></div>' +
        '</div>' +

        '<div class="panel" id="bots" style="margin-top:16px"><div class="row-between">' +
        '<div><h3 style="margin-bottom:2px">Trust Score — try a bot wave</h3>' +
        '<p class="small muted" style="margin:0">Synthetic bot-log model: AUC ' + Number(bm.roc_auc).toFixed(3) + ' · ' +
        'at 98% human acceptance it catches ' + Math.round(bm.at_98pct_human_accept.bot_recall * 100) + '% of bots ' +
        '(the other half are “stealth” bots that mimic humans).</p></div>' +
        '<button class="btn btn-ghost btn-sm" type="button" id="botwave-btn">🤖 Simulate 25 bot boops</button>' +
        '</div></div>' +

        '<div class="panel" style="margin-top:16px"><h3>Allocation — who gets the pot</h3>' +
        '<p class="small muted">weight = verified boops × (0.25 + long-wait risk). Pot days are split by weight.</p>' +
        rowsHtml + '</div>' +

        '<div class="panel" style="margin-top:16px"><h3>Recent boop log</h3>' + logHtml + '</div>';

      document.getElementById('add-pot').addEventListener('click', () => {
        state.pot_rm = Math.round((state.pot_rm + 100) * 100) / 100;
        PM.saveState(state);
        render();
      });
      document.getElementById('botwave-btn').addEventListener('click', () => {
        // 25 pre-generated synthetic bot telemetry payloads (seed 20261223, same
        // distributions as app.py sponsor_botwave) scored live by the Trust Score.
        const targetId = board.id[0]; // longest predicted clock (Kingston, 93%)
        const b = state.boops[targetId] || { total: 0, verified: 0 };
        model.botwave.forEach((telem) => {
          const { trust } = PM.trust(telem, model);
          const r4 = Math.round(trust * 10000) / 10000;
          const accepted = r4 >= 0.5;
          b.total += 1;
          if (accepted) b.verified += 1;
          state.boop_log.push({ ts: nowHM(), pet_id: targetId, trust: r4, accepted: accepted, source: 'bot-sim' });
        });
        state.boops[targetId] = b;
        if (state.boop_log.length > 300) state.boop_log = state.boop_log.slice(-300);
        PM.saveState(state);
        render();
      });
    }
    render();
  }

  // -------------------------------------------------------------------------
  // page: method
  // -------------------------------------------------------------------------
  async function pageMethod() {
    const [meta, verify] = await Promise.all([
      PM.fetchJSON('meta.json'),
      fetch(PM.root + 'verify_report.json').then((r) => (r.ok ? r.json() : null)).catch(() => null)
    ]);
    PM.footerReset(meta);
    const m = meta.metrics;
    const d = meta.profile;

    const q = m.adoption.risk_quintiles.map((x) =>
      '<tr><td>Q' + x.quintile + (x.quintile === 1 ? ' (lowest)' : (x.quintile === 5 ? ' (highest)' : '')) + '</td>' +
      '<td class="num-right">' + x.n + '</td><td class="num-right"><b>' + (x.actual_long_wait_rate * 100).toFixed(1) + '%</b></td></tr>').join('');

    const econ = Object.keys(m.economics.scenarios).map((name) => {
      const s = m.economics.scenarios[name];
      return '<tr><td>' + name.charAt(0).toUpperCase() + name.slice(1) + '</td>' +
        '<td class="num-right">$' + Number(s.monthly_funds_usd).toLocaleString('en-US') + '</td>' +
        '<td class="num-right">$' + Number(s.monthly_cost_usd).toFixed(2) + '</td>' +
        '<td class="num-right">' + Number(s.funds_per_cost_ratio).toFixed(0) + '×</td></tr>';
    }).join('');

    const tr = d.adoption;
    const pw = d.pawpularity;
    const bt = m.boop_trust;
    const corrMax = Math.max(Math.abs(m.pawpularity.corr_min), Math.abs(m.pawpularity.corr_max));

    let engineHtml = '';
    if (verify) {
      const p = verify.parity;
      const fsz = verify.files ? verify.files['model.json'] : null;
      const modelSizeTxt = fsz ? ((fsz.bytes / 1024 / 1024).toFixed(1) + ' MB raw · ~' + Math.round(fsz.gzip_bytes / 1024) + ' KB gzipped') : '~0.9 MB';
      engineHtml =
        '<div class="panel" id="engine"><h3>⚙️ How the static demo runs the model in your browser</h3>' +
        '<p class="small"><b>Exact tree export, not ONNX.</b> We tried the ONNX route first (skl2onnx 1.21 → onnxruntime-web). ' +
        'skl2onnx converted the HistGradientBoostingClassifier into one <span class="kbd">TreeEnsembleClassifier</span> node, but it encodes every categorical split as a single ' +
        '<span class="kbd">BRANCH_LEQ</span> threshold — the 5-class model has <b>5,729</b> categorical split nodes. ' +
        'The resulting ONNX probabilities differed from scikit-learn by up to <b>' + verify.onnx_attempt.clf5_max_abs_prob_diff_vs_sklearn_on_3972_test_rows.toFixed(3) +
        '</b> (mean ' + verify.onnx_attempt.clf5_mean_abs_prob_diff.toFixed(3) + ') on the 3,972 test rows, so we rejected it rather than ship an approximation.</p>' +
        '<p class="small">Instead, <span class="kbd">build_export.py</span> exports the exact trees (' + fmtInt(verify.model_size.trees_total) + ' trees · ' +
        fmtInt(verify.model_size.clf5_nodes + verify.model_size.long_nodes) + ' nodes · ' + fmtInt(verify.model_size.bitsets_unique) + ' categorical bitsets) to ' +
        '<span class="kbd">data/model.json</span> (' + modelSizeTxt + ') and this page traverses them in plain JavaScript. ' +
        'The same traversal was re-implemented in Python and verified against scikit-learn\'s <span class="kbd">predict_proba</span>:</p>' +
        '<div class="table-scroll"><table class="tbl">' +
        '<tr><th>Parity check (exported engine vs scikit-learn)</th><th class="num-right">Result</th></tr>' +
        '<tr><td>All 3,972 test profiles — 5-class probabilities, max |Δ|</td><td class="num-right"><b>' + p.clf5_max_abs_prob_diff_vs_sklearn.toExponential(1) + '</b></td></tr>' +
        '<tr><td>All 3,972 test profiles — long-wait head, max |Δ|</td><td class="num-right"><b>' + p.long_max_abs_prob_diff_vs_sklearn.toExponential(1) + '</b></td></tr>' +
        '<tr><td>Wait index, max |Δ| days</td><td class="num-right">' + p.wait_index_max_abs_diff_days_vs_sklearn.toExponential(1) + '</td></tr>' +
        '<tr><td>Predicted class agreement</td><td class="num-right">' + (p.pred_class_match_rate_vs_sklearn * 100).toFixed(1) + '%</td></tr>' +
        '<tr><td>120 random form profiles (edge cases: unknown breed, missing name, empty description) — max |Δ|</td><td class="num-right">' + Math.max(p.synthetic_clf5_max_abs_prob_diff, p.synthetic_long_max_abs_prob_diff).toExponential(1) + '</td></tr>' +
        '<tr><td>Match with <span class="kbd">artifacts/test_scored.csv</span> (4-dp rounded)</td><td class="num-right">' + p.vs_artifacts_test_scored_csv_rounded.p5_max_abs_diff.toFixed(4) + ' / ' + p.vs_artifacts_test_scored_csv_rounded.wait_index_max_abs_diff.toFixed(4) + '</td></tr>' +
        '<tr><td>Boop Trust Score — max |Δ| on sample telemetry</td><td class="num-right">' + p.boop_trust_max_abs_diff.toExponential(1) + '</td></tr>' +
        '<tr><td>State: covers, boops, pot</td><td class="num-right">browser localStorage only — no server, no account, no API call</td></tr>' +
        '</table></div>' +
        '<p class="small muted" style="margin-top:8px">Raw numbers: <span class="kbd">verify_report.json</span> (written by <span class="kbd">build_export.py</span>). ' +
        'Zero-cost hosting: the whole site is static files — GitHub Pages free tier, $0 inference.</p></div>';
    }

    $('#method-root').innerHTML =
      '<section class="hero" style="padding-bottom:10px">' +
      '<span class="eyebrow">Method · model card · validation</span>' +
      '<h1>What is really under the hood</h1>' +
      '<p class="lede">Everything here was measured on the official PetFinder.my starter CSVs (' + fmtInt(d.adoption.train_rows) +
      ' labelled adoption profiles, ' + fmtInt(d.pawpularity.rows) + ' Pawpularity photo records). No fabricated numbers: every figure below is produced by ' +
      '<span class="kbd">analyze.py</span> and saved to <span class="kbd">artifacts/metrics.json</span>.</p>' +
      '</section>' +

      '<div class="grid-2">' +
      '<div class="panel"><h3>The task</h3>' +
      '<p class="small">Predict <b>AdoptionSpeed</b> (5 ordinal classes: same day → 91+ days / not adopted) from a pet\'s listing fields. The product uses two heads from the same features:</p>' +
      '<ul class="small"><li><b>Long-wait risk</b> — probability the pet waits 31+ days (class ≥ 3). Sets the “risk” badge.</li>' +
      '<li><b>Wait index</b> — probability-weighted class midpoints (0 / 4 / 19 / 60 / 120 days) → the Wait Clock goal.</li></ul>' +
      '<h3 style="margin-top:14px">Validation design (honest split)</h3>' +
      '<p class="small">5-fold <b>GroupKFold by RescuerID</b>: the same rescuer never appears in both train and validation. A random split leaks rescuers and inflates accuracy (' +
      m.adoption.multiclass_stratifiedcv_leaky.accuracy + ' vs ' + m.adoption.multiclass_groupcv.accuracy + ' — the optimistic gap is real, so we quote the grouped number).</p>' +
      '<div class="table-scroll"><table class="tbl">' +
      '<tr><th>Metric (rescuer-group CV)</th><th class="num-right">Value</th></tr>' +
      '<tr><td>5-class accuracy (majority baseline ' + m.adoption.multiclass_groupcv.majority_baseline_accuracy + ')</td><td class="num-right"><b>' + m.adoption.multiclass_groupcv.accuracy + '</b></td></tr>' +
      '<tr><td>5-class macro-F1</td><td class="num-right">' + m.adoption.multiclass_groupcv.macro_f1 + '</td></tr>' +
      '<tr><td>5-class quadratic weighted kappa</td><td class="num-right">' + m.adoption.multiclass_groupcv.qwk + '</td></tr>' +
      '<tr><td>Long-wait ROC-AUC</td><td class="num-right"><b>' + m.adoption.longwait_groupcv.roc_auc + '</b></td></tr>' +
      '<tr><td>Long-wait accuracy / F1</td><td class="num-right">' + m.adoption.longwait_groupcv.accuracy + ' / ' + m.adoption.longwait_groupcv.f1 + '</td></tr>' +
      '<tr><td>Long-wait Brier score</td><td class="num-right">' + m.adoption.longwait_groupcv.brier + '</td></tr>' +
      '<tr><td>Class 4 (“91+ days / not adopted”) AUC</td><td class="num-right">' + m.adoption.class4_groupcv.roc_auc + '</td></tr>' +
      '<tr><td>Top-decile precision (base rate ' + m.adoption.longwait_groupcv.base_rate + ')</td><td class="num-right">' + m.adoption.top_decile_precision + ' · lift ' + m.adoption.top_decile_lift + '×</td></tr>' +
      '<tr><td>Logistic baseline (5-class acc)</td><td class="num-right">' + m.adoption.multiclass_logreg_groupcv.accuracy + '</td></tr>' +
      '</table></div>' +
      '<p class="small muted" style="margin-top:8px">Model: scikit-learn <b>HistGradientBoostingClassifier</b> (300 iterations max with early stopping, lr 0.05, depth 8), categorical features for breed/state/colour/health/paperwork. Trained in ~20 s on CPU.</p>' +
      '</div>' +

      '<div><div class="panel"><h3>Ranking is what the product needs</h3>' +
      '<p class="small muted">Quintile of predicted long-wait risk → share that actually waited 31+ days (out-of-fold):</p>' +
      '<div class="table-scroll"><table class="tbl"><tr><th>Risk quintile</th><th class="num-right">n</th><th class="num-right">actual long-wait rate</th></tr>' + q + '</table></div></div>' +
      '<div class="panel"><h3>Honest error analysis</h3><ul class="small">' +
      '<li>5-class accuracy is modest (' + m.adoption.multiclass_groupcv.accuracy + ') — AdoptionSpeed is noisy and partly driven by things the data does not record (rescuer network, timing). We use the model to <b>prioritise</b>, never to promise a date.</li>' +
      '<li>Calibration is good in the middle of the range — the long-wait probabilities line up with observed rates (chart below).</li>' +
      '<li>Max |correlation| between Pawpularity and its 12 photo flags is ' + corrMax + ' → we do <b>not</b> sell “photo tips” (see below).</li>' +
      '<li>Known drift: listings are historical (2019–2021, Malaysia). We re-validate on fresh shelter data before any pilot.</li>' +
      '</ul></div></div></div>' +

      '<section><div class="section-head"><h2>Charts (all produced from the official starter CSVs)</h2></div>' +
      '<div class="grid-2">' +
      '<figure style="margin:0"><img class="chart" src="../charts/01_adoption_speed_dist.png" alt="adoption speed distribution"><figcaption class="chart-cap">AdoptionSpeed across 14,993 labelled profiles: 410 / 3,090 / 4,037 / 3,259 / 4,197 — 49.7% waited 31+ days.</figcaption></figure>' +
      '<figure style="margin:0"><img class="chart" src="../charts/03_model_comparison.png" alt="model comparison"><figcaption class="chart-cap">Random CV is optimistic by ~2 points; we quote the rescuer-grouped CV.</figcaption></figure>' +
      '<figure style="margin:0"><img class="chart" src="../charts/05_calibration_longwait.png" alt="calibration"><figcaption class="chart-cap">Long-wait head is calibrated (10 quantile bins, out-of-fold).</figcaption></figure>' +
      '<figure style="margin:0"><img class="chart" src="../charts/09_quintile_lift.png" alt="quintile lift"><figcaption class="chart-cap">The top quintile really did wait 31+ days 75% of the time (base 49.7%).</figcaption></figure>' +
      '<figure style="margin:0"><img class="chart" src="../charts/04_confusion_matrix.png" alt="confusion matrix"><figcaption class="chart-cap">Errors stay next to the true class: the model ranks/probabilities better than it classifies.</figcaption></figure>' +
      '<figure style="margin:0"><img class="chart" src="../charts/06_feature_importance.png" alt="feature importance"><figcaption class="chart-cap">Permutation importance: age, breed, photos, quantity, sterilisation drive long-wait risk.</figcaption></figure>' +
      '<figure style="margin:0"><img class="chart" src="../charts/02_longwait_by_photoamt.png" alt="long wait by photos"><figcaption class="chart-cap">0-photo listings wait 31+ days 72% of the time (n=341) — association, not causation.</figcaption></figure>' +
      '</div></section>' +

      '<section><div class="panel"><h3>🧪 Negative result: the 12 Pawpularity photo flags do not predict the score</h3>' +
      '<div class="grid-2" style="align-items:center"><div><p class="small">We tried the famous Pawpularity 12 binary flags (Focus, Eyes, Face, Near, …, Blur) on ' + fmtInt(m.pawpularity.n) +
      ' records: Ridge R² = <b>' + m.pawpularity.ridge_r2 + '</b> (RMSE ' + m.pawpularity.ridge_rmse + ' vs baseline ' + m.pawpularity.mean_baseline_rmse + '), HGB R² = <b>' + m.pawpularity.hgb_r2 +
      '</b>. Pearson r stays within [' + m.pawpularity.corr_min + ', ' + m.pawpularity.corr_max + ']. <b>Conclusion:</b> photo appeal lives in the image pixels, not in the 12 check-box flags. ' +
      'Instead of selling fake “Pawpularity tips”, Pawmentum uses Pawpularity only as motivation for the free <b>Boop</b> loop — and tells judges this plainly.</p></div>' +
      '<img class="chart" src="../charts/07_pawpularity_negative.png" alt="pawpularity negative result"></div></div></section>' +

      '<section><div class="panel"><h3>🤖 Trust Score (bot filter) — documented synthetic data</h3>' +
      '<div class="grid-2" style="align-items:center"><div><p class="small">No real bot logs exist in the starter data, so we wrote down an explicit, <b>documented synthetic</b> generator (' +
      fmtInt(bt.n) + ' boop sessions, ' + Math.round(bt.bot_share * 100) + '% bots; 45% “obvious” + 55% “stealth” bots that mimic humans). ' +
      'Features: dwell time, pointer moves, inter-boop interval, account age, boops/hour, headless flag, rhythm regularity, verified share link, scroll events, extra taps. Logistic regression → AUC <b>' + bt.roc_auc +
      '</b>. At 98% human acceptance the filter catches <b>' + Math.round(bt.at_98pct_human_accept.bot_recall * 100) + '%</b> of bots (threshold ' + bt.at_98pct_human_accept.threshold + ').</p>' +
      '<p class="small muted">This is a design demonstration, not a claim about real traffic: the Phase-2 pilot replaces the generator with consented, aggregate interaction metrics reviewed against the same fairness checks. ' +
      'The static demo scores boops in your browser with the exported logistic weights; the sponsor dashboard\'s bot wave replays 25 pre-generated synthetic bot payloads (seed 20261223) — all 25 are rejected.</p></div>' +
      '<img class="chart" src="../charts/08_boop_trust_roc.png" alt="trust score ROC"></div></div></section>' +

      '<section><div class="panel"><h3>💰 Cost vs funds per 1,000 active users / month</h3>' +
      '<div class="grid-2" style="align-items:center"><div>' +
      '<p class="small">Costs: static hosting on the free tier ($0) + ~$1/mo custom domain; the exported model is ~0.9 MB of JSON (~274 KB gzipped) and runs in the browser → <b>$0 marginal inference</b>; ' +
      'per 1,000 users total ≈ <b>$1/month</b>. Payment fees (~2.9% + $0.30) are shown separately and can be donor-covered.</p>' +
      '<p class="small muted" style="margin:-4px 0 8px">Static demo build: the exported model is <span class="kbd">data/model.json</span> — 0.9 MB raw, ' + (verify && verify.files ? Math.round(verify.files['model.json'].gzip_bytes / 1024) : 258) + ' KB gzipped — and runs in the browser (no ONNX runtime, no server).</p>' +
      '<div class="table-scroll"><table class="tbl"><tr><th>Scenario</th><th class="num-right">Funds / mo</th><th class="num-right">Cost / mo</th><th class="num-right">Funds : cost</th></tr>' + econ + '</table></div>' +
      '<p class="small muted" style="margin-top:6px">Assumptions (see artifacts/metrics.json → economics): donor rate 5/15/25%, avg donation $3/5/7, 1/2/4 sponsors at $100/150/250, pawtner pass 0.5/2/5% at $6/8/10. Pilot numbers to validate.</p>' +
      '</div><img class="chart" src="../charts/10_unit_economics.png" alt="unit economics"></div></div></section>' +

      '<section>' + engineHtml + '</section>' +

      '<section><div class="panel"><h3>Data audit (verified from the official starter CSVs)</h3><div class="grid-2">' +
      '<div class="table-scroll"><table class="tbl"><tr><th>Adoption Prediction</th><th class="num-right">Value</th></tr>' +
      '<tr><td>train.csv rows × cols</td><td class="num-right">' + fmtInt(tr.train_rows) + ' × ' + tr.train_cols + '</td></tr>' +
      '<tr><td>test.csv rows × cols</td><td class="num-right">' + fmtInt(tr.test_rows) + ' × ' + tr.test_cols + '</td></tr>' +
      '<tr><td>AdoptionSpeed 0–4 counts</td><td class="num-right">' + [0, 1, 2, 3, 4].map((k) => tr.adoption_speed_counts[k]).join(' / ') + '</td></tr>' +
      '<tr><td>Dogs / Cats</td><td class="num-right">' + fmtInt(tr.type_counts['1']) + ' / ' + fmtInt(tr.type_counts['2']) + '</td></tr>' +
      '<tr><td>unique Rescuers</td><td class="num-right">' + fmtInt(tr.rescuer_unique) + '</td></tr>' +
      '<tr><td>top rescuer listings</td><td class="num-right">' + tr.rescuer_top_listings + '</td></tr>' +
      '<tr><td>missing Name / Description</td><td class="num-right">' + fmtInt(tr.missing_name) + ' / ' + fmtInt(tr.missing_description) + '</td></tr>' +
      '<tr><td>0-photo listings</td><td class="num-right">' + (tr.photo_amt_zero_share * 100).toFixed(1) + '%</td></tr>' +
      '<tr><td>State values</td><td class="num-right">' + tr.state_unique + '</td></tr></table></div>' +
      '<div class="table-scroll"><table class="tbl"><tr><th>Pawpularity</th><th class="num-right">Value</th></tr>' +
      '<tr><td>train rows × cols</td><td class="num-right">' + fmtInt(pw.rows) + ' × ' + pw.cols + '</td></tr>' +
      '<tr><td>score mean ± sd</td><td class="num-right">' + pw.score_mean + ' ± ' + pw.score_std + '</td></tr>' +
      '<tr><td>score min / max</td><td class="num-right">' + pw.score_min + ' / ' + pw.score_max + '</td></tr>' +
      '<tr><td>ID overlap with Adoption data</td><td class="num-right">' + pw.id_overlap_with_adoption + '</td></tr>' +
      '<tr><td colspan="2" class="small muted">Label tables: ' + tr.label_tables.breed_labels + ' breeds · ' + tr.label_tables.color_labels + ' colours · ' + tr.label_tables.state_labels + ' states</td></tr></table></div>' +
      '</div></div></section>';
  }

  // -------------------------------------------------------------------------
  // boot
  // -------------------------------------------------------------------------
  const pages = { home: pageHome, analyze: pageAnalyze, board: pageBoard, pet: pagePet, sponsor: pageSponsor, method: pageMethod };

  async function boot() {
    const page = document.body.dataset.page;
    if (!page || !pages[page]) return;
    try {
      await pages[page]();
      document.body.dataset.ready = '1';
    } catch (err) {
      console.error(err);
      const main = document.querySelector('main');
      if (main) {
        const div = document.createElement('div');
        div.className = 'wrap';
        div.innerHTML = '<div class="panel" style="margin-top:20px"><h3>Could not load the demo data</h3>' +
          '<p class="small muted">' + esc(String(err && err.message ? err.message : err)) + '</p>' +
          '<p class="small muted">If you opened this file directly from disk, browsers block <span class="kbd">fetch()</span> on <span class="kbd">file://</span>. ' +
          'Run a tiny local server instead: <span class="kbd">python3 -m http.server 8000</span> in this folder, then open <span class="kbd">http://127.0.0.1:8000/</span>.</p></div>';
        main.appendChild(div);
      }
      document.body.dataset.ready = 'error';
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
