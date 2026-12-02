/* Figure « La mémoire d'une vieille action » : un petit oscillateur latent, pas de saute-mouton (volume conservé)
   contre le même pas multiplié par rho < 1 (volume qui se contracte). Une poussée donnée au pas 0 sépare deux
   trajectoires jumelles ; on suit l'écart (l'effet de la vieille action) et l'aire d'un nuage d'états.
   Usage : window.figLAWMMemoire(el), el = <div class="figmount"> vide dans un .board. Dépend de d3 7.9. Préfixe : sm-.
   window.figLAWMMemoire.verifier() renvoie le déterminant du pas de saute-mouton (doit valoir 1). */
(function () {
  'use strict';
  var W0 = Math.PI, DT = 0.1, N = 80; // période 2 s, une image = 0,1 s, 8 s de déroulé
  var CSS = [
    '.sm-root{display:flex;flex-direction:column;gap:.8rem;min-width:0}',
    '.sm-panels{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:.7rem}',
    '.sm-narrow .sm-panels{grid-template-columns:minmax(0,1fr)}',
    '.sm-panel{position:relative;height:260px;background:#12151b;border:1px solid var(--board-line);border-radius:4px;overflow:hidden}',
    '.sm-panel svg{position:absolute;inset:0;width:100%;height:100%}',
    '.sm-cap{position:absolute;left:.6rem;top:.4rem;right:.6rem;font-family:var(--font-ui);font-size:.72rem;letter-spacing:.04em;color:var(--board-soft);pointer-events:none}',
    '.sm-cap b{text-transform:uppercase;letter-spacing:.09em;color:var(--board-ink);margin-right:.35rem}',
    '.sm-ax{stroke:#2a303c}', '.sm-tick{fill:var(--board-soft);font-family:var(--font-ui);font-size:11px}',
    '.sm-cloud{fill:var(--c-grid);fill-opacity:.18;stroke:var(--c-grid);stroke-width:1.2}',
    '.sm-ref{fill:none;stroke:var(--board-soft);stroke-width:1.2;opacity:.7}',
    '.sm-kick{fill:none;stroke:var(--c-x);stroke-width:1.6}',
    '.sm-gap{stroke:var(--c-j);stroke-width:2.4}',
    '.sm-pa{fill:var(--board-soft)}.sm-pb{fill:var(--c-x)}',
    '.sm-plot{position:relative;height:170px;background:#12151b;border:1px solid var(--board-line);border-radius:4px}',
    '.sm-plot svg{position:absolute;inset:0;width:100%;height:100%}',
    '.sm-lc{fill:none;stroke-width:2}'
  ].join('');
  function injecte() { if (document.getElementById('sm-css')) return; var s = document.createElement('style'); s.id = 'sm-css'; s.textContent = CSS; document.head.appendChild(s); }

  // Saute-mouton (kick-drift-kick) pour V(q) = W0^2 q^2 / 2, masse 1 ; puis échelle rho (1 = conservatif).
  function pas(z, rho) {
    var q = z[0], p = z[1];
    p = p - .5 * DT * W0 * W0 * q; q = q + DT * p; p = p - .5 * DT * W0 * W0 * q;
    return [rho * q, rho * p];
  }
  function matrice(rho) { var a = pas([1, 0], rho), b = pas([0, 1], rho); return [[a[0], b[0]], [a[1], b[1]]]; }

  window.figLAWMMemoire = function (el) {
    if (!window.d3) { el.innerHTML = '<p class="nofig">Figure indisponible (d3 manquant).</p>'; return; }
    injecte();
    var st = { k: 0, rho: .97, joue: false };
    el.innerHTML =
      '<div class="sm-root"><div class="sm-panels">' +
      '<div class="sm-panel" data-r="a"><div class="sm-cap"><b>Volume conservé</b>saute-mouton, comme LeHami</div></div>' +
      '<div class="sm-panel" data-r="b"><div class="sm-cap"><b>Volume qui fond</b><span data-r="capb"></span></div></div>' +
      '</div>' +
      '<div class="sm-plot" data-r="plot"></div>' +
      '<div class="controls"><button type="button" data-a="jouer">▶ Dérouler 8 s</button><button type="button" data-a="raz">Revenir au pas 0</button>' +
      '<label for="sm-rho">Échelle par pas ρ</label><input id="sm-rho" type="range" min="0.9" max="0.995" step="0.005" value="0.97"><output data-r="rho"></output></div>' +
      '<p class="hint" data-r="msg"></p></div>';
    var root = el.querySelector('.sm-root'), q = function (s) { return el.querySelector(s); };

    var S = 240, sc = d3.scaleLinear().domain([-1.6, 1.6]);
    function panneau(sel) {
      var svg = d3.select(q(sel)).append('svg').attr('viewBox', '0 0 ' + S + ' ' + S).attr('preserveAspectRatio', 'xMidYMid meet');
      var X = sc.copy().range([14, S - 14]), Y = sc.copy().range([S - 14, 14]);
      svg.append('line').attr('class', 'sm-ax').attr('x1', X(-1.6)).attr('x2', X(1.6)).attr('y1', Y(0)).attr('y2', Y(0));
      svg.append('line').attr('class', 'sm-ax').attr('x1', X(0)).attr('x2', X(0)).attr('y1', Y(-1.6)).attr('y2', Y(1.6));
      svg.append('text').attr('class', 'sm-tick').attr('x', X(1.55)).attr('y', Y(0) - 4).attr('text-anchor', 'end').text('q');
      svg.append('text').attr('class', 'sm-tick').attr('x', X(0) + 4).attr('y', Y(1.45)).text('p / ω₀');
      return { svg: svg, X: X, Y: Y, cloud: svg.append('path').attr('class', 'sm-cloud'), ref: svg.append('path').attr('class', 'sm-ref'),
        kick: svg.append('path').attr('class', 'sm-kick'), gap: svg.append('line').attr('class', 'sm-gap'),
        a: svg.append('circle').attr('class', 'sm-pa').attr('r', 4), b: svg.append('circle').attr('class', 'sm-pb').attr('r', 4.5) };
    }
    var PA = panneau('[data-r="a"]'), PB = panneau('[data-r="b"]');

    // Plot de l'écart selon l'âge de la poussée
    var plot = d3.select(q('[data-r="plot"]')).append('svg').attr('viewBox', '0 0 600 170').attr('preserveAspectRatio', 'none');
    var px = d3.scaleLinear().domain([0, N]).range([44, 590]), py = d3.scaleLinear().domain([0, .6]).range([150, 14]);
    plot.append('line').attr('class', 'sm-ax').attr('x1', 44).attr('x2', 590).attr('y1', 150).attr('y2', 150);
    plot.append('line').attr('class', 'sm-ax').attr('x1', 44).attr('x2', 44).attr('y1', 14).attr('y2', 150);
    [0, 20, 40, 60, 80].forEach(function (k) { plot.append('text').attr('class', 'sm-tick').attr('x', px(k)).attr('y', 164).attr('text-anchor', 'middle').text(k === 0 ? '0' : (k / 10) + ' s'); });
    plot.append('text').attr('class', 'sm-tick').attr('x', 50).attr('y', 24).text('effet encore visible de la poussée du départ');
    var la = plot.append('path').attr('class', 'sm-lc').attr('stroke', 'var(--board-soft)');
    var lb = plot.append('path').attr('class', 'sm-lc').attr('stroke', 'var(--c-x)');
    var cur = plot.append('line').attr('stroke', 'var(--c-j)').attr('stroke-dasharray', '3 3').attr('y1', 14).attr('y2', 150);

    var Z0 = [1, 0], KICK = .4; // état de départ, poussée sur l'impulsion
    var DISK = d3.range(64).map(function (i) { var a = 2 * Math.PI * i / 64; return [Z0[0] + .18 * Math.cos(a), Z0[1] + .18 * Math.sin(a)]; });

    function traj(z, rho, n) { var out = [z]; for (var i = 0; i < n; i++) { z = pas(z, rho); out.push(z); } return out; }
    function aire(pts) { var s = 0; for (var i = 0; i < pts.length; i++) { var a = pts[i], b = pts[(i + 1) % pts.length]; s += a[0] * b[1] - b[0] * a[1]; } return Math.abs(s) / 2; }
    // coordonnées affichées : (q, p / W0) pour que les orbites soient rondes
    function v(z) { return [z[0], z[1] / W0]; }

    function maj() {
      var k = st.k, rho = st.rho;
      [[PA, 1], [PB, rho]].forEach(function (pp) {
        var P = pp[0], r = pp[1];
        var ra = traj(Z0, r, k), rb = traj([Z0[0], Z0[1] + KICK * W0], r, k);
        var cl = DISK.map(function (z) { return traj([z[0], z[1] * W0], r, k)[k]; });
        var L = d3.line().x(function (d) { return P.X(v(d)[0]); }).y(function (d) { return P.Y(v(d)[1]); });
        P.cloud.attr('d', L(cl) + 'Z'); P.ref.attr('d', L(ra)); P.kick.attr('d', L(rb));
        var A = v(ra[k]), B = v(rb[k]);
        P.a.attr('cx', P.X(A[0])).attr('cy', P.Y(A[1])); P.b.attr('cx', P.X(B[0])).attr('cy', P.Y(B[1]));
        P.gap.attr('x1', P.X(A[0])).attr('y1', P.Y(A[1])).attr('x2', P.X(B[0])).attr('y2', P.Y(B[1]));
        P.aire = aire(cl.map(v));
      });
      function ecarts(r) { var ra = traj(Z0, r, N), rb = traj([Z0[0], Z0[1] + KICK * W0], r, N); return ra.map(function (z, i) { var a = v(z), b = v(rb[i]); return Math.hypot(a[0] - b[0], a[1] - b[1]); }); }
      var ea = ecarts(1), eb = ecarts(rho), L2 = d3.line().x(function (d, i) { return px(i); }).y(function (d) { return py(Math.min(.6, d)); });
      la.attr('d', L2(ea.slice(0, k + 1))); lb.attr('d', L2(eb.slice(0, k + 1)));
      cur.attr('x1', px(k)).attr('x2', px(k));
      var a0 = Math.PI * .18 * .18;
      q('[data-r="msg"]').textContent = 'Pas ' + k + ' (' + (k / 10).toFixed(1).replace('.', ',') + ' s). Aire du nuage : ' +
        (PA.aire / a0 * 100).toFixed(0) + ' % à gauche, ' + (PB.aire / a0 * 100).toFixed(0) + ' % à droite. Effet de la poussée : ' +
        ea[k].toFixed(2).replace('.', ',') + ' contre ' + eb[k].toFixed(2).replace('.', ',') + '.';
    }
    function lis() { st.rho = +q('#sm-rho').value; q('[data-r="rho"]').textContent = st.rho.toFixed(3).replace('.', ','); q('[data-r="capb"]').textContent = 'le même pas × ' + st.rho.toFixed(3).replace('.', ','); }

    var raf, dernier;
    function boucle(ts) {
      if (!st.joue) return;
      if (dernier === undefined || ts - dernier > 70) { dernier = ts; st.k++; maj(); }
      if (st.k >= N) { st.joue = false; q('[data-a="jouer"]').textContent = '▶ Dérouler 8 s'; return; }
      raf = requestAnimationFrame(boucle);
    }
    q('[data-a="jouer"]').addEventListener('click', function () {
      if (st.k >= N) st.k = 0;
      st.joue = !st.joue; this.textContent = st.joue ? '❚❚ Pause' : '▶ Dérouler 8 s'; dernier = undefined;
      if (st.joue) raf = requestAnimationFrame(boucle);
    });
    q('[data-a="raz"]').addEventListener('click', function () { st.joue = false; cancelAnimationFrame(raf); st.k = 0; q('[data-a="jouer"]').textContent = '▶ Dérouler 8 s'; maj(); });
    q('#sm-rho').addEventListener('input', function () { lis(); maj(); });
    new ResizeObserver(function (e) { root.classList.toggle('sm-narrow', e[0].contentRect.width < 520); }).observe(root);
    lis(); st.k = 30; maj();
  };
  window.figLAWMMemoire.verifier = function () { var M = matrice(1); return { det: M[0][0] * M[1][1] - M[0][1] * M[1][0] }; };
})();
