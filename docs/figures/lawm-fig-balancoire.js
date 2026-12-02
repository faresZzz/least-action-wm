/* Figure « Le pendule trop faible » : pendule + portrait de phase avec courbes d'énergie.
   Trois façons d'agir (rien, pousser tout droit, pomper), force du moteur et frottement réglables.
   Usage : window.figLAWMBalancoire(el), el = <div class="figmount"> vide dans un .board.
   Dépend de d3 7.9 et de figures/lawm-physique.js. Préfixe CSS : sb-. */
(function () {
  'use strict';
  var PI = Math.PI;
  var CSS = [
    '.sb-root{display:flex;flex-direction:column;gap:.8rem;min-width:0}',
    '.sb-panels{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:.7rem}',
    '.sb-narrow .sb-panels{grid-template-columns:minmax(0,1fr)}',
    '.sb-panel{position:relative;height:290px;background:#12151b;border:1px solid var(--board-line);border-radius:4px;overflow:hidden}',
    '.sb-panel svg{position:absolute;inset:0;width:100%;height:100%}',
    '.sb-cap{position:absolute;left:.6rem;top:.4rem;font-family:var(--font-ui);font-size:.72rem;letter-spacing:.06em;color:var(--board-soft);pointer-events:none}',
    '.sb-cap b{text-transform:uppercase;letter-spacing:.09em;color:var(--board-ink);margin-right:.35rem}',
    '.sb-lvl{fill:none;stroke:#3a4150;stroke-width:1}',
    '.sb-sep{fill:none;stroke:var(--c-x);stroke-width:1.4;stroke-dasharray:5 4;opacity:.8}',
    '.sb-ax{stroke:#2a303c;stroke-width:1}',
    '.sb-tick{fill:var(--board-soft);font-family:var(--font-ui);font-size:11px}',
    '.sb-trail{fill:none;stroke:var(--c-grid);stroke-width:1.8;opacity:.9}',
    '.sb-dot{fill:var(--c-x);stroke:#12151b;stroke-width:2}',
    '.sb-goal{fill:none;stroke:var(--c-i);stroke-width:1.5;stroke-dasharray:3 3}',
    '.sb-pgoal{fill:none;stroke:var(--c-i);stroke-dasharray:.04 .04}',
    '.sb-rod{stroke:var(--board-ink);stroke-linecap:round}',
    '.sb-mass{fill:var(--c-x);stroke:#12151b}',
    '.sb-ghost{fill:none;stroke:var(--board-soft);stroke-dasharray:.03 .06;opacity:.6}',
    '.sb-torque{fill:none;stroke-linecap:round}',
    '.sb-bar{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:.6rem;align-items:center;font-family:var(--font-ui);font-size:.82rem;color:var(--board-soft)}',
    '.sb-track{height:8px;background:#1b1f28;border-radius:4px;position:relative;overflow:hidden}',
    '.sb-fill{position:absolute;inset:0 auto 0 0;background:var(--c-grid);width:0}',
    '.sb-mark{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--c-x);left:100%;transform:translateX(-2px)}',
    '.sb-msg{font-family:var(--font-ui);font-size:.88rem;color:var(--board-ink);min-height:1.4em}',
    '.sb-msg .ok{color:var(--c-i)}.sb-msg .ko{color:var(--c-j)}'
  ].join('');

  function injecte() { if (document.getElementById('sb-css')) return; var s = document.createElement('style'); s.id = 'sb-css'; s.textContent = CSS; document.head.appendChild(s); }

  window.figLAWMBalancoire = function (el) {
    var Ph = window.LAWMPhys; if (!Ph || !window.d3) { el.innerHTML = '<p class="nofig">Figure indisponible (bibliothèque manquante).</p>'; return; }
    injecte();
    var p = Object.assign({}, Ph.P), mgl = p.m * p.g * p.L, Etop = 2 * mgl;
    var etat = { s: [0, 0], t: 0, mode: 'pomper', umax: 4, joue: false, trace: [[0, 0]], leve: null, tenu: null, dedans: 0, u: 0, amax: 0 };

    el.innerHTML =
      '<div class="sb-root">' +
      '<div class="sb-panels">' +
      '<div class="sb-panel" data-r="pend"><div class="sb-cap"><b>Le pendule</b>1 kg · 1 m</div></div>' +
      '<div class="sb-panel" data-r="phase"><div class="sb-cap"><b>Plan des états</b>angle θ · vitesse ω</div></div>' +
      '</div>' +
      '<div class="sb-bar"><span>Énergie</span><div class="sb-track"><div class="sb-fill"></div><div class="sb-mark" title="énergie du sommet"></div></div><output data-r="e">0 %</output></div>' +
      '<div class="controls" role="group" aria-label="Façon d’agir">' +
      '<button type="button" data-m="rien">Ne rien faire</button>' +
      '<button type="button" data-m="pousser">Pousser tout droit</button>' +
      '<button type="button" data-m="pomper" aria-pressed="true">Pomper</button>' +
      '<button type="button" data-a="jouer">▶ Lancer</button>' +
      '<button type="button" data-a="raz">Remettre en bas</button>' +
      '</div>' +
      '<div class="controls">' +
      '<label for="sb-umax">Moteur</label><input id="sb-umax" type="range" min="1" max="12" step="0.5" value="4"><output data-r="umax"></output>' +
      '<label for="sb-gam">Frottement γ</label><input id="sb-gam" type="range" min="0" max="1" step="0.05" value="0"><output data-r="gam"></output>' +
      '</div>' +
      '<div class="sb-msg" aria-live="polite"></div>' +
      '</div>';
    var root = el.querySelector('.sb-root');
    var q = function (s) { return el.querySelector(s); };

    // --- Panneau pendule
    var pend = d3.select(q('[data-r="pend"]')).append('svg').attr('viewBox', '-1.6 -1.45 3.2 2.9').attr('preserveAspectRatio', 'xMidYMid meet');
    pend.append('circle').attr('class', 'sb-ghost').attr('r', 1).attr('stroke-width', .012);
    pend.append('circle').attr('class', 'sb-pgoal').attr('cx', 0).attr('cy', -1).attr('r', .17).attr('stroke-width', .02);
    pend.append('text').attr('x', .24).attr('y', -1.12).attr('class', 'sb-tick').style('font-size', '.13px').text('but : en haut, immobile');
    var arc = pend.append('path').attr('class', 'sb-torque').attr('stroke-width', .05);
    var rod = pend.append('line').attr('class', 'sb-rod').attr('x1', 0).attr('y1', 0).attr('stroke-width', .045);
    pend.append('circle').attr('r', .05).attr('fill', 'var(--board-ink)');
    var mass = pend.append('circle').attr('class', 'sb-mass').attr('r', .11).attr('stroke-width', .025);

    // --- Panneau phase
    var ph = d3.select(q('[data-r="phase"]')).append('svg');
    var W = 480, Hh = 290, mg = { l: 34, r: 12, t: 26, b: 26 };
    ph.attr('viewBox', '0 0 ' + W + ' ' + Hh).attr('preserveAspectRatio', 'none');
    var x = d3.scaleLinear().domain([-PI, PI]).range([mg.l, W - mg.r]);
    var y = d3.scaleLinear().domain([-9, 9]).range([Hh - mg.b, mg.t]);
    ph.append('line').attr('class', 'sb-ax').attr('x1', x(-PI)).attr('x2', x(PI)).attr('y1', y(0)).attr('y2', y(0));
    ph.append('line').attr('class', 'sb-ax').attr('x1', x(0)).attr('x2', x(0)).attr('y1', y(-9)).attr('y2', y(9));
    [[-PI, '−π (haut)'], [0, '0 (bas)'], [PI, 'π (haut)']].forEach(function (t) {
      ph.append('text').attr('class', 'sb-tick').attr('x', x(t[0])).attr('y', Hh - 8).attr('text-anchor', t[0] < 0 ? 'start' : t[0] > 0 ? 'end' : 'middle').text(t[1]);
    });
    [-6, 6].forEach(function (v) { ph.append('text').attr('class', 'sb-tick').attr('x', mg.l - 4).attr('y', y(v) + 4).attr('text-anchor', 'end').text(v); });
    ph.append('text').attr('class', 'sb-tick').attr('x', mg.l - 4).attr('y', y(8.2)).attr('text-anchor', 'end').text('ω');
    // Courbes d'énergie : ω = ±sqrt(2 (e - g (1 - cos θ))) (m = L = 1)
    function courbe(e, sgn) {
      var pts = [];
      for (var i = 0; i <= 240; i++) { var th = -PI + 2 * PI * i / 240, r = 2 * (e - p.g * (1 - Math.cos(th))); if (r >= 0) pts.push([th, sgn * Math.sqrt(r)]); else pts.push(null); }
      return pts;
    }
    var ligne = d3.line().defined(function (d) { return d; }).x(function (d) { return x(d[0]); }).y(function (d) { return y(d[1]); });
    [2, 5, 9, 14, 24, 30].forEach(function (e) { [1, -1].forEach(function (s) { ph.append('path').attr('class', 'sb-lvl').attr('d', ligne(courbe(e, s))); }); });
    [1, -1].forEach(function (s) { ph.append('path').attr('class', 'sb-sep').attr('d', ligne(courbe(2 * p.g, s))); });
    ph.append('text').attr('class', 'sb-tick').attr('x', x(1.75)).attr('y', y(5.3)).style('fill', 'var(--c-x)').text('énergie du sommet');
    ph.append('rect').attr('class', 'sb-goal').attr('x', x(PI - .1)).attr('width', x(PI) - x(PI - .1)).attr('y', y(.5)).attr('height', y(-.5) - y(.5));
    ph.append('rect').attr('class', 'sb-goal').attr('x', x(-PI)).attr('width', x(-PI + .1) - x(-PI)).attr('y', y(.5)).attr('height', y(-.5) - y(.5));
    var trail = ph.append('path').attr('class', 'sb-trail');
    var dot = ph.append('circle').attr('class', 'sb-dot').attr('r', 5);

    function wrap(th) { return ((th + PI) % (2 * PI) + 2 * PI) % (2 * PI) - PI; }

    function dessine() {
      var th = etat.s[0], bx = Math.sin(th), by = Math.cos(th);
      rod.attr('x2', bx).attr('y2', by); mass.attr('cx', bx).attr('cy', by);
      // arc de couple : longueur proportionnelle à u / umax max (12 N·m)
      var u = etat.u, a0 = th + PI / 2, span = (u / 12) * 1.6, r = .38;
      if (Math.abs(u) < .05) arc.attr('d', null); else {
        var a1 = a0 + span; // angle mesuré depuis le bas, sens trigonométrique de theta
        var P0 = [r * Math.sin(th), r * Math.cos(th)], P1 = [r * Math.sin(th + span), r * Math.cos(th + span)];
        arc.attr('d', 'M' + P0[0] + ',' + P0[1] + ' A' + r + ',' + r + ' 0 0,' + (span > 0 ? 0 : 1) + ' ' + P1[0] + ',' + P1[1])
          .attr('stroke', u > 0 ? 'var(--c-i)' : 'var(--c-j)');
      }
      // trace de phase (coupée aux passages de ±π)
      var segs = [], cur = [];
      etat.trace.forEach(function (s, i) {
        var w = wrap(s[0]);
        if (cur.length && Math.abs(w - cur[cur.length - 1][0]) > PI) { segs.push(cur); cur = []; }
        cur.push([w, Math.max(-9, Math.min(9, s[1]))]);
      });
      segs.push(cur);
      trail.attr('d', segs.map(function (sg) { return d3.line().x(function (d) { return x(d[0]); }).y(function (d) { return y(d[1]); })(sg); }).join(''));
      dot.attr('cx', x(wrap(th))).attr('cy', y(Math.max(-9, Math.min(9, etat.s[1]))));
      var e = Ph.energie(etat.s, p) / Etop;
      q('.sb-fill').style.width = Math.min(100, 100 * e) + '%';
      q('[data-r="e"]').textContent = Math.round(100 * e) + ' %';
    }

    function message() {
      var m = q('.sb-msg'), t = etat.t.toFixed(1).replace('.', ',');
      if (etat.tenu !== null) m.innerHTML = '<span class="ok">Levé à ' + etat.leve.toFixed(1).replace('.', ',') + ' s, tenu 1 s à ' + etat.tenu.toFixed(1).replace('.', ',') + ' s.</span>';
      else if (etat.leve !== null) m.innerHTML = '<span class="ok">Levé à ' + etat.leve.toFixed(1).replace('.', ',') + ' s</span> · t = ' + t + ' s';
      else if (etat.joue) m.textContent = 't = ' + t + ' s · couple ' + etat.u.toFixed(1).replace('.', ',') + ' N·m';
      else if (etat.t > 0) m.innerHTML = '<span class="ko">Pas levé en ' + t + ' s.</span> Angle maximal atteint : ' + etat.amax.toFixed(2).replace('.', ',') + ' rad (le haut est à 3,14).';
      else m.textContent = 'Choisis une façon d’agir, puis lance. Le moteur donne ' + String(etat.umax).replace('.', ',') + ' N·m ; tenir le pendule à l’horizontale en demande 9,81.';
    }

    function commande() {
      if (etat.mode === 'rien') return 0;
      if (etat.mode === 'pousser') return etat.umax;
      return Ph.pompe(etat.s, etat.umax, p);
    }

    var raf = null, dernier = null, DUREE = 15;
    function pas(ts) {
      if (!etat.joue) return;
      if (dernier === null) dernier = ts;
      var dt = Math.min(.05, (ts - dernier) / 1000); dernier = ts;
      var n = 4, h = dt / n;
      for (var i = 0; i < n; i++) { etat.u = commande(); etat.s = Ph.rk4(etat.s, etat.u, h, p); }
      etat.t += dt;
      etat.amax = Math.max(etat.amax, Math.abs(etat.s[0]));
      etat.trace.push(etat.s.slice()); if (etat.trace.length > 900) etat.trace.shift();
      if (Ph.dansBoite(etat.s)) { if (etat.leve === null) etat.leve = etat.t; etat.dedans += dt; if (etat.dedans >= 1 && etat.tenu === null) etat.tenu = etat.t; } else etat.dedans = 0;
      dessine(); message();
      if (etat.t >= DUREE || (etat.tenu !== null && etat.t > etat.tenu + 1.5)) { etat.joue = false; boutonJouer(); message(); return; }
      raf = requestAnimationFrame(pas);
    }
    function boutonJouer() { q('[data-a="jouer"]').textContent = etat.joue ? '❚❚ Pause' : '▶ Lancer'; }
    function raz() { etat.joue = false; cancelAnimationFrame(raf); etat.s = [0, 0]; etat.t = 0; etat.u = 0; etat.trace = [[0, 0]]; etat.leve = etat.tenu = null; etat.dedans = 0; etat.amax = 0; boutonJouer(); dessine(); message(); }

    el.querySelectorAll('[data-m]').forEach(function (b) {
      b.addEventListener('click', function () {
        etat.mode = b.dataset.m;
        el.querySelectorAll('[data-m]').forEach(function (o) { o.setAttribute('aria-pressed', o === b ? 'true' : 'false'); });
        raz();
      });
    });
    q('[data-a="jouer"]').addEventListener('click', function () {
      if (!etat.joue && (etat.t >= DUREE || etat.tenu !== null)) raz();
      etat.joue = !etat.joue; dernier = null; boutonJouer(); if (etat.joue) raf = requestAnimationFrame(pas); else message();
    });
    q('[data-a="raz"]').addEventListener('click', raz);
    var su = q('#sb-umax'), sg = q('#sb-gam');
    function lis() {
      etat.umax = +su.value; p.gamma = +sg.value;
      q('[data-r="umax"]').textContent = String(etat.umax).replace('.', ',') + ' N·m (' + (etat.umax / mgl).toFixed(2).replace('.', ',') + ' mgL)';
      q('[data-r="gam"]').textContent = String(p.gamma.toFixed(2)).replace('.', ',') + ' s⁻¹';
    }
    su.addEventListener('input', function () { lis(); raz(); });
    sg.addEventListener('input', function () { lis(); raz(); });

    var ro = new ResizeObserver(function (e) { root.classList.toggle('sb-narrow', e[0].contentRect.width < 560); });
    ro.observe(root);
    lis(); dessine(); message();
  };
})();
