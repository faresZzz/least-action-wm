/* Figure « Le gramien selon la forme du pas » : W_H = somme_j F^j G G^T (F^j)^T pour un pas linéaire 2 x 2.
   Cinq formes : rotation, contraction, cisaillement, point haut (hyperbolique), pendule amorti (linéarisé en bas).
   Gauche : lambda_min et lambda_max de W_H selon H (échelles log). Droite : l'ellipse des arrivées atteignables
   avec un effort unité, { J a : |a| <= 1 } = W_H^(1/2) (disque unité), à l'horizon choisi.
   Usage : window.figLAWMGramien(el). Dépend de d3 7.9. Préfixe : sg-.
   window.figLAWMGramien.verifier() contrôle les formules fermées du cisaillement et de la rotation. */
(function () {
  'use strict';
  var HMAX = 400;
  var CSS = [
    '.sg-root{display:flex;flex-direction:column;gap:.8rem;min-width:0}',
    '.sg-grid{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:.7rem}',
    '.sg-narrow .sg-grid{grid-template-columns:minmax(0,1fr)}',
    '.sg-panel{position:relative;background:#12151b;border:1px solid var(--board-line);border-radius:4px;overflow:hidden}',
    '.sg-panel svg{display:block;width:100%;height:auto}',
    '.sg-cap{position:absolute;left:.6rem;top:.35rem;right:.6rem;font-family:var(--font-ui);font-size:.72rem;letter-spacing:.04em;color:var(--board-soft);pointer-events:none}',
    '.sg-cap b{text-transform:uppercase;letter-spacing:.09em;color:var(--board-ink);margin-right:.35rem}',
    '.sg-ax{stroke:#2a303c}', '.sg-grid-l{stroke:#1d222b}', '.sg-tick{fill:var(--board-soft);font-family:var(--font-ui);font-size:11px}',
    '.sg-min{fill:none;stroke:var(--c-x);stroke-width:2.2}', '.sg-max{fill:none;stroke:var(--c-grid);stroke-width:2.2}',
    '.sg-ref{fill:none;stroke:var(--c-i);stroke-width:1.4;stroke-dasharray:5 4}',
    '.sg-cur{stroke:var(--c-j);stroke-dasharray:3 3}',
    '.sg-ell{fill:var(--c-x);fill-opacity:.14;stroke:var(--c-x);stroke-width:2}',
    '.sg-axe1{stroke:var(--c-grid);stroke-width:2}', '.sg-axe2{stroke:var(--c-x);stroke-width:2}',
    '.sg-eq{font-size:1rem;overflow-x:auto;color:var(--board-ink)}',
    '.sg-read{font-family:var(--font-ui);font-size:.86rem;color:var(--board-ink)}'
  ].join('');
  function injecte() { if (document.getElementById('sg-css')) return; var s = document.createElement('style'); s.id = 'sg-css'; s.textContent = CSS; document.head.appendChild(s); }
  function fr(x, d) { return x.toFixed(d).replace('.', ','); }
  function sci(x) { if (x === 0) return '0'; var e = Math.floor(Math.log10(Math.abs(x))); if (e >= -2 && e <= 4) return fr(x, Math.max(0, 2 - e)); return fr(x / Math.pow(10, e), 2) + '·10' + String(e).replace('-', '⁻').replace(/[0-9]/g, function (c) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]; }); }

  function mul(A, v) { return [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]]; }
  function eig(W) { var a = W[0], b = W[1], d = W[2], m = (a + d) / 2, r = Math.sqrt(Math.max(0, (a - d) * (a - d) / 4 + b * b)), lmax = m + r, det = a * d - b * b; return [Math.max(det / lmax, 1e-30), lmax]; }
  // W_H pour H = 1..HMAX ; renvoie [{W:[a,b,d], l:[min,max]}]
  function serie(F, G) {
    var out = [], v = G.slice(), W = [0, 0, 0];
    for (var H = 1; H <= HMAX; H++) { W = [W[0] + v[0] * v[0], W[1] + v[0] * v[1], W[2] + v[1] * v[1]]; out.push({ W: W.slice(), l: eig(W) }); v = mul(F, v); }
    return out;
  }
  // Pendule linéarisé en bas, état (theta, omega/omega0), une image = 0,1 s, couple tenu une image (m = L = 1).
  function pendule(gam) {
    var w0 = Math.sqrt(9.81), h = .1 / 50;
    function f(s, u) { return [s[1] * w0, (-w0 * w0 * s[0] - gam * s[1] * w0 + u) / w0]; }
    function img(s, u) { for (var i = 0; i < 50; i++) { var k1 = f(s, u), k2 = f([s[0] + h / 2 * k1[0], s[1] + h / 2 * k1[1]], u), k3 = f([s[0] + h / 2 * k2[0], s[1] + h / 2 * k2[1]], u), k4 = f([s[0] + h * k3[0], s[1] + h * k3[1]], u); s = [s[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), s[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])]; } return s; }
    var c1 = img([1, 0], 0), c2 = img([0, 1], 0);
    return { F: [[c1[0], c2[0]], [c1[1], c2[1]]], G: img([0, 0], 1) };
  }
  function rot(w) { return [[Math.cos(w), -Math.sin(w)], [Math.sin(w), Math.cos(w)]]; }

  var MODES = {
    rotation: { nom: 'Rotation', p: { lab: 'angle par pas ω', min: .05, max: 1, step: .01, val: .31 },
      sys: function (w) { return { F: rot(w), G: [0, 1] }; },
      ref: function (H) { return H / 2; }, refLab: 'H / 2',
      tex: 'F = R_\\omega,\\quad G = e_2 \\qquad \\lambda_{\\min}(W_H) \\approx \\lambda_{\\max}(W_H) \\approx \\tfrac{H}{2}',
      dit: 'Les deux valeurs propres croissent comme H : chaque direction devient bon marché. Le conditionnement reste borné.' },
    contraction: { nom: 'Contraction', p: { lab: 'échelle par pas ρ', min: .8, max: .995, step: .005, val: .95 },
      sys: function (r) { var R = rot(.31); return { F: [[r * R[0][0], r * R[0][1]], [r * R[1][0], r * R[1][1]]], G: [0, 1] }; },
      ref: function (H, r) { return 1 / (1 - r * r); }, refLab: '‖G‖² / (1 − ρ²)',
      tex: 'F = \\rho R_\\omega,\\ \\lVert F \\rVert = \\rho < 1 \\qquad W_H \\preceq \\frac{\\lVert G \\rVert^2}{1-\\rho^2}\\, I',
      dit: 'Le gramien plafonne : au-delà d’environ 1 / (1 − ρ) pas, attendre plus longtemps n’achète presque plus rien.' },
    cisaillement: { nom: 'Cisaillement', p: { lab: 'torsion par pas c', min: .05, max: 2, step: .05, val: .5 },
      sys: function (c) { return { F: [[1, 0], [c, 1]], G: [1, 0] }; },
      ref: function (H) { return H / 4; }, refLab: 'H / 4',
      tex: 'F = \\begin{pmatrix}1&0\\\\ c&1\\end{pmatrix},\\ G = e_1 \\qquad \\lambda_{\\min} \\sim \\tfrac{H}{4},\\ \\lambda_{\\max} \\sim \\tfrac{c^2 H^3}{3}',
      dit: 'C’est la forme du vrai pendule en coordonnées action-angle. La plus petite valeur propre croît comme H, la plus grande comme H³ : l’ellipse s’allonge.' },
    hyperbolique: { nom: 'Point haut', p: { lab: 'étirement par pas μ', min: 1.01, max: 1.3, step: .01, val: 1.1 },
      sys: function (m) { return { F: [[m, 0], [0, 1 / m]], G: [Math.SQRT1_2, Math.SQRT1_2] }; },
      ref: function (H, m) { return .5 * (Math.pow(m, 2 * H) - 1) / (m * m - 1); }, refLab: 'borne de (e)',
      tex: 'F = \\operatorname{diag}(\\mu, 1/\\mu) \\qquad \\lambda_{\\max} \\ge \\tfrac{\\lVert v^\\top G\\rVert^2}{\\lVert v \\rVert^2} \\tfrac{\\mu^{2H}-1}{\\mu^2-1},\\quad \\lambda_{\\min} \\le \\tfrac{\\lVert w^\\top G\\rVert^2}{\\lVert w \\rVert^2}\\tfrac{1}{1-\\mu^{-2}}',
      dit: 'Près du sommet, une direction s’étire comme μ^H et l’autre plafonne : le conditionnement explose, le gradient devient mal posé.' },
    pendule: { nom: 'Pendule amorti', p: { lab: 'frottement γ (s⁻¹)', min: 0, max: 1, step: .05, val: .3 },
      sys: function (g) { return pendule(g); }, ref: null, refLab: '',
      tex: '\\ddot\\theta = -\\omega_0^2\\,\\theta - \\gamma\\,\\dot\\theta + u \\qquad \\text{(linéarisé en bas, une image = 0{,}1 s)}',
      dit: 'Sans frottement, le gramien croît sans fin. Avec un frottement γ, il plafonne après un temps d’ordre 1/γ : se contracter devient alors juste, et l’avantage d’une structure conservative doit fondre.' }
  };

  window.figLAWMGramien = function (el) {
    if (!window.d3) { el.innerHTML = '<p class="nofig">Figure indisponible.</p>'; return; }
    injecte();
    var st = { mode: 'cisaillement', par: .5, H: 60, run: false };
    var boutons = Object.keys(MODES).map(function (k) { return '<button type="button" data-m="' + k + '"' + (k === st.mode ? ' aria-pressed="true"' : '') + '>' + MODES[k].nom + '</button>'; }).join('');
    el.innerHTML = '<div class="sg-root"><div class="controls" role="group" aria-label="Forme du pas">' + boutons + '</div>' +
      '<div class="sg-eq" data-r="eq"></div>' +
      '<div class="sg-grid"><div class="sg-panel" data-r="plot"><div class="sg-cap"><b>Valeurs propres de W_H</b><span style="color:var(--c-x)">plus petite</span> · <span style="color:var(--c-grid)">plus grande</span> · <span style="color:var(--c-i)">référence</span></div></div>' +
      '<div class="sg-panel" data-r="ell"><div class="sg-cap"><b>Arrivées à effort 1</b>forme de l’ellipse (échelle ajustée)</div></div></div>' +
      '<div class="controls"><label for="sg-par" data-r="plab"></label><input id="sg-par" type="range"><output data-r="pval"></output>' +
      '<label for="sg-h">Horizon H</label><input id="sg-h" type="range" min="1" max="' + HMAX + '" step="1" value="60"><output data-r="hval"></output>' +
      '<button type="button" data-a="anim">▶ Faire grandir H</button></div>' +
      '<p class="sg-read" data-r="read"></p><p class="hint" data-r="dit"></p></div>';
    var root = el.querySelector('.sg-root'), q = function (s) { return el.querySelector(s); };

    var PW = 420, PH = 280, x = d3.scaleLog().domain([1, HMAX]).range([46, PW - 10]), y = d3.scaleLog().domain([1e-3, 1e8]).range([PH - 24, 44]).clamp(true);
    var ps = d3.select(q('[data-r="plot"]')).append('svg').attr('viewBox', '0 0 ' + PW + ' ' + PH);
    [1e-2, 1, 1e2, 1e4, 1e6, 1e8].forEach(function (v) {
      ps.append('line').attr('class', 'sg-grid-l').attr('x1', 46).attr('x2', PW - 10).attr('y1', y(v)).attr('y2', y(v));
      ps.append('text').attr('class', 'sg-tick').attr('x', 42).attr('y', y(v) + 4).attr('text-anchor', 'end').text(sci(v));
    });
    [1, 10, 100].forEach(function (v) { ps.append('text').attr('class', 'sg-tick').attr('x', x(v)).attr('y', PH - 8).attr('text-anchor', 'middle').text(v); });
    ps.append('text').attr('class', 'sg-tick').attr('x', PW - 12).attr('y', PH - 8).attr('text-anchor', 'end').text('H');
    var pref = ps.append('path').attr('class', 'sg-ref'), pmin = ps.append('path').attr('class', 'sg-min'), pmax = ps.append('path').attr('class', 'sg-max');
    var pcur = ps.append('line').attr('class', 'sg-cur').attr('y1', 44).attr('y2', PH - 24);

    var ES = 240, es = d3.select(q('[data-r="ell"]')).append('svg').attr('viewBox', '0 0 ' + ES + ' ' + ES);
    es.append('line').attr('class', 'sg-ax').attr('x1', 10).attr('x2', ES - 10).attr('y1', ES / 2).attr('y2', ES / 2);
    es.append('line').attr('class', 'sg-ax').attr('x1', ES / 2).attr('x2', ES / 2).attr('y1', 24).attr('y2', ES - 10);
    var ell = es.append('ellipse').attr('class', 'sg-ell'), a1 = es.append('line').attr('class', 'sg-axe1'), a2 = es.append('line').attr('class', 'sg-axe2');

    var data = null;
    function calc() {
      var M = MODES[st.mode], sys = M.sys(st.par); data = serie(sys.F, sys.G);
      var L = function (k) { return d3.line().defined(function (d) { return isFinite(d[1]) && d[1] > 0; }).x(function (d) { return x(d[0]); }).y(function (d) { return y(d[1]); }); };
      pmin.attr('d', L()(data.map(function (d, i) { return [i + 1, d.l[0]]; })));
      pmax.attr('d', L()(data.map(function (d, i) { return [i + 1, d.l[1]]; })));
      pref.attr('d', M.ref ? L()(d3.range(1, HMAX + 1).map(function (H) { return [H, M.ref(H, st.par)]; })) : null);
    }
    function vue() {
      var d = data[st.H - 1], W = d.W, l = d.l, ang = .5 * Math.atan2(2 * W[1], W[0] - W[2]);
      var r1 = Math.sqrt(l[1]), r2 = Math.sqrt(l[0]), s = (ES / 2 - 22) / r1;
      // grand axe selon l'angle ang (coordonnées : x = 1re composante, y = 2e, vers le haut)
      var cx = ES / 2, cy = ES / 2, deg = -ang * 180 / Math.PI;
      ell.attr('cx', cx).attr('cy', cy).attr('rx', r1 * s).attr('ry', Math.max(.6, r2 * s)).attr('transform', 'rotate(' + deg + ' ' + cx + ' ' + cy + ')');
      a1.attr('x1', cx).attr('y1', cy).attr('x2', cx + r1 * s * Math.cos(ang)).attr('y2', cy - r1 * s * Math.sin(ang));
      a2.attr('x1', cx).attr('y1', cy).attr('x2', cx - r2 * s * Math.sin(ang)).attr('y2', cy - r2 * s * Math.cos(ang));
      pcur.attr('x1', x(st.H)).attr('x2', x(st.H));
      q('[data-r="hval"]').textContent = st.H + (st.mode === 'pendule' ? ' images' : ' pas');
      q('[data-r="read"]').innerHTML = 'À H = ' + st.H + ' : plus petite valeur propre <b style="color:var(--c-x)">' + sci(l[0]) + '</b>, plus grande <b style="color:var(--c-grid)">' + sci(l[1]) +
        '</b>, conditionnement ' + sci(l[1] / l[0]) + '. Effort minimal pour un déplacement δ dans la direction la plus chère : ' + sci(.5 / l[0]) + ' × ‖δ‖².';
    }
    function mode(k) {
      st.mode = k; var M = MODES[k], s = q('#sg-par');
      s.min = M.p.min; s.max = M.p.max; s.step = M.p.step; s.value = M.p.val; st.par = M.p.val;
      q('[data-r="plab"]').textContent = M.p.lab; q('[data-r="pval"]').textContent = fr(st.par, 2);
      q('[data-r="dit"]').textContent = M.dit;
      if (window.katex) katex.render(M.tex, q('[data-r="eq"]'), { throwOnError: false, displayMode: true }); else q('[data-r="eq"]').textContent = M.tex;
      el.querySelectorAll('[data-m]').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.m === k); });
      calc(); vue();
    }
    el.querySelectorAll('[data-m]').forEach(function (b) { b.addEventListener('click', function () { mode(b.dataset.m); }); });
    q('#sg-par').addEventListener('input', function () { st.par = +this.value; q('[data-r="pval"]').textContent = fr(st.par, 2); calc(); vue(); });
    q('#sg-h').addEventListener('input', function () { st.H = +this.value; vue(); });
    var raf;
    q('[data-a="anim"]').addEventListener('click', function () {
      var b = this; if (st.run) { st.run = false; b.textContent = '▶ Faire grandir H'; return; }
      st.run = true; b.textContent = '❚❚ Pause'; if (st.H >= HMAX) st.H = 1; var t0 = null, H0 = st.H;
      function f(ts) { if (!st.run) return; if (t0 === null) t0 = ts; st.H = Math.min(HMAX, Math.round(H0 * Math.pow(10, (ts - t0) / 2500)) || 1); q('#sg-h').value = st.H; vue();
        if (st.H < HMAX) raf = requestAnimationFrame(f); else { st.run = false; b.textContent = '▶ Faire grandir H'; } }
      raf = requestAnimationFrame(f);
    });
    new ResizeObserver(function (e) { root.classList.toggle('sg-narrow', e[0].contentRect.width < 560); }).observe(root);
    mode(st.mode);
  };

  window.figLAWMGramien.verifier = function () {
    var c = .5, H = 300, s = serie([[1, 0], [c, 1]], [1, 0])[H - 1].W;
    var att = [H, c * H * (H - 1) / 2, c * c * (H - 1) * H * (2 * H - 1) / 6];
    var detAtt = c * c * H * H * (H - 1) * (H + 1) / 12, det = s[0] * s[2] - s[1] * s[1];
    var r = serie(rot(.31), [0, 1])[999 > HMAX ? HMAX - 1 : 999].l;
    return { cisaillement: [s[0] / att[0], s[1] / att[1], s[2] / att[2], det / detAtt], rotation_sur_H2: [r[0] / (HMAX / 2), r[1] / (HMAX / 2)] };
  };
  if (typeof module !== 'undefined') module.exports = { serie: serie, eig: eig, rot: rot, pendule: pendule };
})();
