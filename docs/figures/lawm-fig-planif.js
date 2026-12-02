/* Figure « Le planificateur par gradient, sur la vraie physique » (bras oracle du protocole, en miniature).
   Adam + projection dans [-umax, umax], un couple par bloc de 3 images, 8 départs, coût du protocole (version oracle).
   Le gradient est pris par différences centrées (même valeur que la rétropropagation à 1e-6 près) : c'est une
   illustration qui tourne dans la page, pas un résultat du projet.
   Usage : window.figLAWMPlanif(el). Dépend de d3 7.9 et de figures/lawm-physique.js. Préfixe : sp-. */
(function () {
  'use strict';
  var PI = Math.PI;
  var CSS = [
    '.sp-root{display:flex;flex-direction:column;gap:.8rem;min-width:0}',
    '.sp-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2fr);gap:.7rem}',
    '.sp-narrow .sp-grid{grid-template-columns:minmax(0,1fr)}',
    '.sp-col{display:flex;flex-direction:column;gap:.7rem;min-width:0}',
    '.sp-panel{position:relative;background:#12151b;border:1px solid var(--board-line);border-radius:4px;overflow:hidden}',
    '.sp-panel svg{display:block;width:100%;height:auto}',
    '.sp-cap{position:absolute;left:.6rem;top:.35rem;font-family:var(--font-ui);font-size:.72rem;letter-spacing:.04em;color:var(--board-soft);pointer-events:none}',
    '.sp-cap b{text-transform:uppercase;letter-spacing:.09em;color:var(--board-ink);margin-right:.35rem}',
    '.sp-ax{stroke:#2a303c}', '.sp-tick{fill:var(--board-soft);font-family:var(--font-ui);font-size:11px}',
    '.sp-band{fill:var(--c-i);opacity:.15}', '.sp-th{fill:none;stroke:var(--c-x);stroke-width:2}',
    '.sp-bar{fill:var(--c-grid)}', '.sp-bar.neg{fill:var(--c-j)}', '.sp-lim{stroke:var(--board-soft);stroke-dasharray:3 3}',
    '.sp-cost{fill:none;stroke:var(--c-z);stroke-width:1.8}',
    '.sp-rod{stroke:var(--board-ink);stroke-width:.045;stroke-linecap:round}', '.sp-mass{fill:var(--c-x);stroke:#12151b;stroke-width:.025}',
    '.sp-msg{font-family:var(--font-ui);font-size:.88rem;color:var(--board-ink);min-height:1.4em}',
    '.sp-msg .ok{color:var(--c-i)}.sp-msg .ko{color:var(--c-j)}'
  ].join('');
  function injecte() { if (document.getElementById('sp-css')) return; var s = document.createElement('style'); s.id = 'sp-css'; s.textContent = CSS; document.head.appendChild(s); }
  function fr(x, d) { return x.toFixed(d).replace('.', ','); }

  window.figLAWMPlanif = function (el) {
    var Ph = window.LAWMPhys; if (!Ph || !window.d3) { el.innerHTML = '<p class="nofig">Figure indisponible.</p>'; return; }
    injecte();
    var p = Object.assign({}, Ph.P), st = { H: 42, lambda: .1, P: null, plan: null, run: false, lecture: null };
    el.innerHTML =
      '<div class="sp-root">' +
      '<div class="controls" role="group" aria-label="Horizon"><span class="hint">Horizon</span>' +
      '<button type="button" data-h="21">21 images (2,1 s)</button><button type="button" data-h="42" aria-pressed="true">42 images (4,2 s)</button><button type="button" data-h="81">81 images (8,1 s)</button></div>' +
      '<div class="controls" role="group" aria-label="Poids de l’effort"><span class="hint">Poids de l’effort λ</span>' +
      '<button type="button" data-l="0">0</button><button type="button" data-l="0.1" aria-pressed="true">0,1</button>' +
      '<button type="button" data-a="go">▶ Planifier</button><button type="button" data-a="play" disabled>Jouer le plan</button></div>' +
      '<div class="sp-grid"><div class="sp-col">' +
      '<div class="sp-panel" data-r="pend"><div class="sp-cap"><b>Le plan joué</b></div></div>' +
      '<div class="sp-panel" data-r="cost"><div class="sp-cap"><b>Coût</b>au fil des itérations</div></div>' +
      '</div><div class="sp-col">' +
      '<div class="sp-panel" data-r="theta"><div class="sp-cap"><b>Angle θ(t)</b>la bande verte est le but</div></div>' +
      '<div class="sp-panel" data-r="u"><div class="sp-cap"><b>Couples choisis</b>un par bloc de 3 images, bornés à ±4 N·m</div></div>' +
      '</div></div>' +
      '<div class="sp-msg" aria-live="polite"></div></div>';
    var root = el.querySelector('.sp-root'), q = function (s) { return el.querySelector(s); };

    // pendule
    var pend = d3.select(q('[data-r="pend"]')).append('svg').attr('viewBox', '-1.5 -1.45 3 2.9');
    pend.append('circle').attr('r', 1).attr('fill', 'none').attr('stroke', '#3a4150').attr('stroke-width', .012).attr('stroke-dasharray', '.03 .05');
    pend.append('circle').attr('cx', 0).attr('cy', -1).attr('r', .16).attr('fill', 'none').attr('stroke', 'var(--c-i)').attr('stroke-width', .02).attr('stroke-dasharray', '.04 .04');
    var rod = pend.append('line').attr('class', 'sp-rod').attr('x1', 0).attr('y1', 0), mass = pend.append('circle').attr('class', 'sp-mass').attr('r', .11);
    pend.append('circle').attr('r', .045).attr('fill', 'var(--board-ink)');
    function posePendule(th) { rod.attr('x2', Math.sin(th)).attr('y2', Math.cos(th)); mass.attr('cx', Math.sin(th)).attr('cy', Math.cos(th)); }

    // theta(t)
    var TW = 560, TH = 190, tsvg = d3.select(q('[data-r="theta"]')).append('svg').attr('viewBox', '0 0 ' + TW + ' ' + TH);
    var tx = d3.scaleLinear().range([40, TW - 10]), ty = d3.scaleLinear().domain([-1.2 * PI, 1.2 * PI]).range([TH - 22, 22]);
    var tband = tsvg.append('g'), tax = tsvg.append('g'), tpath = tsvg.append('path').attr('class', 'sp-th');
    // couples
    var UH = 150, usvg = d3.select(q('[data-r="u"]')).append('svg').attr('viewBox', '0 0 ' + TW + ' ' + UH);
    var uy = d3.scaleLinear().domain([-4.6, 4.6]).range([UH - 10, 24]), ug = usvg.append('g'), uax = usvg.append('g');
    // coût
    var CW = 280, CH = 150, csvg = d3.select(q('[data-r="cost"]')).append('svg').attr('viewBox', '0 0 ' + CW + ' ' + CH);
    var cx = d3.scaleLinear().range([34, CW - 8]), cy = d3.scaleLog().domain([3e-3, 3]).range([CH - 20, 24]).clamp(true);
    var cax = csvg.append('g'), cpath = csvg.append('path').attr('class', 'sp-cost');

    function axes() {
      var H = st.H, dur = H * .1;
      tx.domain([0, dur]);
      tband.selectAll('*').remove(); tax.selectAll('*').remove();
      [PI, -PI].forEach(function (c) { tband.append('rect').attr('class', 'sp-band').attr('x', tx(0)).attr('width', tx(dur) - tx(0)).attr('y', ty(c + .1)).attr('height', ty(c - .1) - ty(c + .1)); });
      tax.append('line').attr('class', 'sp-ax').attr('x1', tx(0)).attr('x2', tx(dur)).attr('y1', ty(0)).attr('y2', ty(0));
      [[PI, 'π'], [0, '0'], [-PI, '−π']].forEach(function (t) { tax.append('text').attr('class', 'sp-tick').attr('x', 34).attr('y', ty(t[0]) + 4).attr('text-anchor', 'end').text(t[1]); });
      for (var s = 0; s <= dur + 1e-9; s += (dur > 5 ? 2 : 1)) tax.append('text').attr('class', 'sp-tick').attr('x', tx(s)).attr('y', TH - 6).attr('text-anchor', 'middle').text(s + ' s');
      uax.selectAll('*').remove();
      uax.append('line').attr('class', 'sp-ax').attr('x1', 40).attr('x2', TW - 10).attr('y1', uy(0)).attr('y2', uy(0));
      [4, -4].forEach(function (v) { uax.append('line').attr('class', 'sp-lim').attr('x1', 40).attr('x2', TW - 10).attr('y1', uy(v)).attr('y2', uy(v)); uax.append('text').attr('class', 'sp-tick').attr('x', 34).attr('y', uy(v) + 4).attr('text-anchor', 'end').text(v > 0 ? '+4' : '−4'); });
      cax.selectAll('*').remove();
      [1, .1, .01].forEach(function (v) { cax.append('text').attr('class', 'sp-tick').attr('x', 30).attr('y', cy(v) + 4).attr('text-anchor', 'end').text(String(v).replace('.', ',')); });
      cax.append('line').attr('class', 'sp-ax').attr('x1', 34).attr('x2', CW - 8).attr('y1', CH - 20).attr('y2', CH - 20);
    }

    function dessinePlan(plan) {
      var etats = Ph.deroule([0, 0], plan, p), H = st.H;
      tpath.attr('d', d3.line().x(function (d, i) { return tx(i * .1); }).y(function (d) { return ty(Math.max(-1.2 * PI, Math.min(1.2 * PI, d[0]))); })(etats));
      var N = plan.length, bw = (TW - 50) / N;
      var b = ug.selectAll('rect').data(plan);
      b.exit().remove();
      b.enter().append('rect').merge(b).attr('class', function (d) { return 'sp-bar' + (d < 0 ? ' neg' : ''); })
        .attr('x', function (d, i) { return 40 + i * bw + 1; }).attr('width', Math.max(1, bw - 2))
        .attr('y', function (d) { return uy(Math.max(0, d)); }).attr('height', function (d) { return Math.abs(uy(d) - uy(0)); });
      posePendule(etats[etats.length - 1][0]);
      return etats;
    }
    function dessineCout(hist, total) {
      cx.domain([0, total]);
      cpath.attr('d', d3.line().x(function (d, i) { return cx(i); }).y(function (d) { return cy(Math.max(3e-3, d)); })(hist));
    }

    var raf;
    function boucle() {
      if (!st.run) return;
      var P = st.P, t0 = performance.now();
      while (!P.fini && performance.now() - t0 < 14) P.iter();
      var D = P.departs[Math.min(P.d, P.departs.length - 1)];
      dessinePlan(P.fini ? P.meilleur.plan : D.u);
      dessineCout(P.fini ? P.meilleur.hist : D.hist, st.iters);
      q('.sp-msg').textContent = P.fini ? '' : 'Départ ' + (P.d + 1) + ' sur 8 · itération ' + P.it + ' sur ' + st.iters + (P.d === 0 ? ' (le départ 1 est le plan nul)' : '');
      if (P.fini) { st.run = false; fin(); return; }
      raf = requestAnimationFrame(boucle);
    }
    function fin() {
      var M = st.P.meilleur, etats = dessinePlan(M.plan), f = etats[etats.length - 1], eff = 0;
      M.plan.forEach(function (u) { eff += u * u * .3; });
      st.plan = M.plan; q('[data-a="play"]').disabled = false; q('[data-a="go"]').textContent = '▶ Planifier';
      var ok = Ph.dansBoite(f), d = Ph.ecartHaut(f[0]);
      q('.sp-msg').innerHTML = (ok ? '<span class="ok">Arrivé dans la boîte du but</span>' : '<span class="ko">Hors de la boîte du but</span>') +
        ' : écart d’angle ' + fr(d, 2) + ' rad, vitesse ' + fr(f[1], 2) + ' rad/s. Effort Σu²Δt = ' + fr(eff, 1) + ' N²·m²·s. Meilleur départ : n° ' + (M.depart + 1) + '.';
    }
    function lance() {
      cancelAnimationFrame(raf); st.iters = 150;
      st.P = Ph.Planificateur([0, 0], { H: st.H, umax: 4, lambda: st.lambda, departs: 8, iters: st.iters, pas: .4, graine: 1234 }, p);
      st.run = true; q('[data-a="play"]').disabled = true; q('[data-a="go"]').textContent = 'Calcul…';
      axes(); raf = requestAnimationFrame(boucle);
    }
    function joue() {
      if (!st.plan) return; cancelAnimationFrame(st.lecture);
      var etats = Ph.deroule([0, 0], st.plan, p), t0 = null;
      function f(ts) { if (t0 === null) t0 = ts; var i = Math.min(etats.length - 1, Math.floor((ts - t0) / 100)); posePendule(etats[i][0]);
        tpath.attr('d', d3.line().x(function (d, j) { return tx(j * .1); }).y(function (d) { return ty(Math.max(-1.2 * PI, Math.min(1.2 * PI, d[0]))); })(etats.slice(0, i + 1)));
        if (i < etats.length - 1) st.lecture = requestAnimationFrame(f); }
      st.lecture = requestAnimationFrame(f);
    }
    el.querySelectorAll('[data-h]').forEach(function (b) { b.addEventListener('click', function () { st.H = +b.dataset.h; el.querySelectorAll('[data-h]').forEach(function (o) { o.setAttribute('aria-pressed', o === b); }); st.run = false; reset(); }); });
    el.querySelectorAll('[data-l]').forEach(function (b) { b.addEventListener('click', function () { st.lambda = +b.dataset.l; el.querySelectorAll('[data-l]').forEach(function (o) { o.setAttribute('aria-pressed', o === b); }); st.run = false; reset(); }); });
    q('[data-a="go"]').addEventListener('click', function () { if (!st.run) lance(); });
    q('[data-a="play"]').addEventListener('click', joue);
    function reset() {
      cancelAnimationFrame(raf); st.plan = null; q('[data-a="play"]').disabled = true; q('[data-a="go"]').textContent = '▶ Planifier';
      axes(); var zero = new Array(st.H / 3).fill(0); dessinePlan(zero); cpath.attr('d', null);
      q('.sp-msg').textContent = 'Plan de départ : couple nul, le pendule reste en bas. Lance le planificateur (' + (st.H > 60 ? 'environ 3 s' : 'environ 1 s') + ' de calcul dans ton navigateur).';
    }
    new ResizeObserver(function (e) { root.classList.toggle('sp-narrow', e[0].contentRect.width < 560); }).observe(root);
    reset();
  };
})();
