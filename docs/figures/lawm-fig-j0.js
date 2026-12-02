/* Figures de J0 (reproduire LeHami), dessinées à partir de window.LAWMJ0 (lawm-j0-donnees.js, généré depuis les
   fichiers bruts par reports/j0_analyse/donnees_page.py). Dépend de d3 7.9. Préfixe CSS : j0-.
   - figLAWMJ0Carte(el)    : la carte des 24 cases (fenêtre du papier, ses 3 graines, notre graine 0).
   - figLAWMJ0Episodes(el) : succès épisode par épisode, nous contre les 3 graines du papier, sur les mêmes 50 épisodes.
   - figLAWMJ0Courbes(el)  : erreur de prédiction de validation, époque par époque.
   - figLAWMJ0Deroule(el)  : le déroulé en boucle ouverte, refait sur L40S le 17/11 (R² latent, erreur d'angle contre le papier).
   figLAWMJ0Carte.verifier() renvoie le nombre de cases décisives dans la fenêtre imprimée (doit valoir 12). */
(function () {
  'use strict';
  var CSS = [
    '.j0-root{display:flex;flex-direction:column;gap:.6rem;min-width:0;font-family:var(--font-ui);color:var(--board-ink)}',
    '.j0-grp{font-size:.74rem;letter-spacing:.04em;font-weight:600;color:var(--board-soft);margin:.5rem 0 .1rem}',
    '.j0-row{display:grid;grid-template-columns:11.5rem minmax(0,1fr) 4.6rem;align-items:center;gap:.5rem;min-height:26px}',
    '.j0-narrow .j0-row{grid-template-columns:7.2rem minmax(0,1fr) 3.9rem}',
    '.j0-lab{font-size:.74rem;line-height:1.15;color:var(--board-ink)}.j0-lab small{display:block;color:var(--board-soft);font-size:.66rem}',
    '.j0-val{font-family:var(--font-mono);font-size:.72rem;text-align:right}',
    '.j0-row svg{width:100%;height:26px;display:block}',
    '.j0-band{fill:var(--c-grid);fill-opacity:.22}.j0-mid{stroke:var(--c-grid);stroke-width:1}',
    '.j0-seed{stroke:var(--board-soft);stroke-width:2}',
    '.j0-in{fill:var(--c-i)}.j0-out{fill:var(--c-j)}.j0-rep{fill-opacity:.0;stroke-width:2}.j0-rep.j0-in{stroke:var(--c-i)}.j0-rep.j0-out{stroke:var(--c-j)}',
    '.j0-leg{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem;font-size:.72rem;color:var(--board-soft)}.j0-leg i{display:inline-block;vertical-align:middle;margin-right:.35rem}',
    '.j0-heat{display:grid;grid-template-columns:5.2rem minmax(0,1fr);gap:2px .5rem;align-items:center}',
    '.j0-heat span{font-size:.72rem;color:var(--board-soft)}.j0-heat svg{width:100%;height:16px;display:block}',
    '.j0-plot{position:relative;height:210px;background:#12151b;border:1px solid var(--board-line);border-radius:4px}',
    '.j0-plot svg{position:absolute;inset:0;width:100%;height:100%}',
    '.j0-tick{fill:var(--board-soft);font-size:11px}.j0-ax{stroke:#2a303c}.j0-line{fill:none;stroke-width:2}'
  ].join('');
  function injecte() { if (document.getElementById('j0-css')) return; var s = document.createElement('style'); s.id = 'j0-css'; s.textContent = CSS; document.head.appendChild(s); }
  function absent(el) { if (window.d3 && window.LAWMJ0) return false; el.innerHTML = '<p class="nofig">Figure indisponible (d3 ou données manquantes).</p>'; return true; }
  var NOM = { a0q: 'LeHami', b0s: 'LeWM' };
  var MES = { mae_theta_rad: 'MAE θ', mae_omega: 'MAE ω', r2_omega: 'R²(ω)', position: 'position', velocity: 'vitesse', both: 'les deux' };
  function dedans(c) { return Math.abs(c.nous - c.moy) <= 2 * c.et + 1e-9; }
  function fmt(v) { var a = Math.abs(v); return a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3); }

  window.figLAWMJ0Carte = function (el) {
    if (absent(el)) return; injecte();
    var C = window.LAWMJ0.cases;
    var groupes = [
      ['Décident · table 2, succès de la planification', C.filter(function (c) { return c.t === 2; })],
      ['Décident · table 1, la sonde lit-elle la vitesse ? (R² de ω)', C.filter(function (c) { return c.t === 1 && c.decide; })],
      ['Rapportées sans décider · table 1, erreurs de la sonde', C.filter(function (c) { return c.t === 1 && !c.decide; })]
    ];
    var html = '<div class="j0-root"><div class="j0-leg">' +
      '<span><i style="width:22px;height:10px;background:var(--c-grid);opacity:.35"></i>fenêtre de la porte : moyenne du papier ± 2 écarts types imprimés</span>' +
      '<span><i style="width:2px;height:12px;background:var(--board-soft)"></i>les 3 graines du papier</span>' +
      '<span><i style="width:10px;height:10px;border-radius:50%;background:var(--c-i)"></i>notre graine, dans la fenêtre</span>' +
      '<span><i style="width:10px;height:10px;border-radius:50%;background:var(--c-j)"></i>hors de la fenêtre</span>' +
      '<span><i style="width:10px;height:10px;border-radius:50%;border:2px solid var(--c-i)"></i>case rapportée sans décider</span></div>';
    var rows = [];
    groupes.forEach(function (g) {
      html += '<div class="j0-grp">' + g[0] + '</div>';
      g[1].forEach(function (c) {
        var id = rows.length; rows.push(c);
        html += '<div class="j0-row"><div class="j0-lab">' + NOM[c.arm] + ' · ' + MES[c.mesure] + '<small>' + c.ligne + (c.unite && c.t === 1 ? ' · ' + c.unite : '') + '</small></div>' +
          '<svg data-k="' + id + '" viewBox="0 0 400 26" preserveAspectRatio="none"></svg><div class="j0-val">' + fmt(c.nous) + '</div></div>';
      });
    });
    el.innerHTML = html + '</div>';
    if (el.clientWidth < 560) el.querySelector('.j0-root').classList.add('j0-narrow');
    rows.forEach(function (c, i) {
      var lo = c.moy - 2 * c.et, hi = c.moy + 2 * c.et, vals = c.graines.concat([c.nous, lo, hi]);
      var a = Math.min.apply(null, vals), b = Math.max.apply(null, vals), pad = Math.max((b - a) * .12, Math.abs(c.moy) * .002, 1e-4);
      var X = d3.scaleLinear().domain([a - pad, b + pad]).range([6, 394]);
      var s = d3.select(el.querySelector('svg[data-k="' + i + '"]'));
      s.append('rect').attr('class', 'j0-band').attr('x', X(lo)).attr('width', Math.max(1, X(hi) - X(lo))).attr('y', 4).attr('height', 18);
      s.append('line').attr('class', 'j0-mid').attr('x1', X(c.moy)).attr('x2', X(c.moy)).attr('y1', 4).attr('y2', 22);
      c.graines.forEach(function (v) { s.append('line').attr('class', 'j0-seed').attr('x1', X(v)).attr('x2', X(v)).attr('y1', 7).attr('y2', 19); });
      s.append('ellipse').attr('class', (dedans(c) ? 'j0-in' : 'j0-out') + (c.decide ? '' : ' j0-rep')).attr('cx', X(c.nous)).attr('cy', 13).attr('rx', 5.5).attr('ry', 5.5);
      s.append('title').text('nous ' + c.nous.toFixed(4) + ' · papier ' + c.moy + ' ± ' + c.et + ' (imprimé) · graines ' + c.graines.map(function (v) { return v.toFixed(4); }).join(', '));
    });
  };
  window.figLAWMJ0Carte.verifier = function () {
    return window.LAWMJ0.cases.filter(function (c) { return c.decide && dedans(c); }).length;
  };

  window.figLAWMJ0Episodes = function (el) {
    if (absent(el)) return; injecte();
    var E = window.LAWMJ0.episodes, html = '<div class="j0-root">';
    var titres = { 'a0q|velocity|6': 'LeHami · vitesse au but · R = 6', 'b0s|position|9': 'LeWM · position au but · R = 9' };
    var noms = ['nous (graine 0)', 'papier, graine 0', 'papier, graine 1', 'papier, graine 2'];
    Object.keys(E).forEach(function (k, gi) {
      html += '<div class="j0-grp">' + titres[k] + '</div><div class="j0-heat">';
      E[k].forEach(function (r, ri) { html += '<span>' + noms[ri] + '</span><svg data-g="' + gi + '" data-r="' + ri + '" viewBox="0 0 ' + r.length * 10 + ' 16" preserveAspectRatio="none"></svg>'; });
      html += '</div>';
    });
    html += '<div class="j0-leg"><span>Une colonne = un des 50 épisodes de test, les mêmes pour les quatre lignes, rangés du plus réussi au moins réussi par le papier.</span>' +
      '<span>Teinte = buts atteints sur les 3 graines du planificateur : 0 <i style="width:12px;height:10px;background:#1b2029"></i>1 <i style="width:12px;height:10px;background:var(--c-grid);opacity:.4"></i>2 <i style="width:12px;height:10px;background:var(--c-grid);opacity:.7"></i>3 <i style="width:12px;height:10px;background:var(--c-grid)"></i></span></div></div>';
    el.innerHTML = html;
    Object.keys(E).forEach(function (k, gi) {
      E[k].forEach(function (r, ri) {
        var s = d3.select(el.querySelector('svg[data-g="' + gi + '"][data-r="' + ri + '"]'));
        r.forEach(function (v, j) {
          s.append('rect').attr('x', j * 10 + .5).attr('y', 1).attr('width', 9).attr('height', 14)
            .attr('fill', v ? 'var(--c-grid)' : '#1b2029').attr('fill-opacity', v ? [0, .4, .7, 1][v] : 1);
        });
      });
    });
  };

  window.figLAWMJ0Courbes = function (el) {
    if (absent(el)) return; injecte();
    var K = window.LAWMJ0.courbes, runs = [['J0_a0q_s0', 'LeHami', 'var(--c-x)'], ['J0_b0s_s0', 'LeWM', 'var(--c-grid)']];
    el.innerHTML = '<div class="j0-root"><div class="j0-plot"></div><div class="j0-leg">' + runs.map(function (r) {
      return '<span><i style="width:18px;height:3px;background:' + r[2] + '"></i>' + r[1] + '</span>'; }).join('') +
      '<span>Chaque modèle se mesure dans son propre espace latent : les deux niveaux ne se comparent pas entre eux, seules les formes se comparent.</span></div></div>';
    var W = 600, H = 210, m = { l: 46, r: 12, t: 12, b: 28 };
    var svg = d3.select(el.querySelector('.j0-plot')).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('preserveAspectRatio', 'none');
    var X = d3.scaleLinear().domain([1, 35]).range([m.l, W - m.r]), Y = d3.scaleLog().domain([.012, .2]).range([H - m.b, m.t]);
    [1, 10, 20, 30, 35].forEach(function (t) { svg.append('text').attr('class', 'j0-tick').attr('x', X(t)).attr('y', H - 9).attr('text-anchor', 'middle').text(t); });
    [.02, .05, .1].forEach(function (t) {
      svg.append('line').attr('class', 'j0-ax').attr('x1', m.l).attr('x2', W - m.r).attr('y1', Y(t)).attr('y2', Y(t));
      svg.append('text').attr('class', 'j0-tick').attr('x', m.l - 6).attr('y', Y(t) + 4).attr('text-anchor', 'end').text(t);
    });
    svg.append('text').attr('class', 'j0-tick').attr('x', W - m.r).attr('y', H - 9 - 12).attr('text-anchor', 'end').text('époque');
    runs.forEach(function (r) {
      var v = K[r[0]];
      svg.append('path').attr('class', 'j0-line').attr('stroke', r[2]).attr('d', d3.line().x(function (d, i) { return X(i + 1); }).y(function (d) { return Y(d); })(v));
    });
  };
  window.figLAWMJ0Deroule = function (el) {
    if (absent(el) || !window.LAWMJ0.deroule) return; injecte();
    var D = window.LAWMJ0.deroule, M = [['a0q', 'LeHami', 'var(--c-x)'], ['b0s', 'LeWM', 'var(--c-grid)']];
    el.innerHTML = '<div class="j0-root"><div class="j0-grp">R² de la position latente prédite (seuil du protocole : 0,5)</div><div class="j0-plot" data-p="r2"></div>' +
      '<div class="j0-grp">Erreur d’angle lue dans le déroulé (25-NN, rad) : trait plein nous, pointillé et bande le papier</div><div class="j0-plot" data-p="th"></div>' +
      '<div class="j0-leg">' + M.map(function (m) { return '<span><i style="width:18px;height:3px;background:' + m[2] + '"></i>' + m[1] + '</span>'; }).join('') +
      '<span><i style="width:18px;height:3px;background:var(--c-j)"></i>impulsion latente p de LeHami (R²)</span></div></div>';
    var W = 600, H = 210, m = { l: 46, r: 12, t: 12, b: 28 };
    function plot(sel, y0, y1, ticks) {
      var svg = d3.select(el.querySelector(sel)).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('preserveAspectRatio', 'none');
      var X = d3.scaleLinear().domain([0, 76]).range([m.l, W - m.r]), Y = d3.scaleLinear().domain([y0, y1]).range([H - m.b, m.t]).clamp(true);
      [0, 10, 20, 30, 42, 60, 76].forEach(function (t) { svg.append('text').attr('class', 'j0-tick').attr('x', X(t)).attr('y', H - 9).attr('text-anchor', 'middle').text(t); });
      ticks.forEach(function (t) {
        svg.append('line').attr('class', 'j0-ax').attr('x1', m.l).attr('x2', W - m.r).attr('y1', Y(t)).attr('y2', Y(t));
        svg.append('text').attr('class', 'j0-tick').attr('x', m.l - 6).attr('y', Y(t) + 4).attr('text-anchor', 'end').text(t);
      });
      svg.append('text').attr('class', 'j0-tick').attr('x', W - m.r).attr('y', H - 21).attr('text-anchor', 'end').text('pas de déroulé');
      return { svg: svg, X: X, Y: Y };
    }
    var a = plot('[data-p="r2"]', -0.5, 1, [-0.5, 0, 0.5, 1]);
    a.svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', a.Y(.5)).attr('y2', a.Y(.5)).attr('stroke', 'var(--board-soft)').attr('stroke-dasharray', '4 4');
    M.forEach(function (mm) {
      var d = D[mm[0]], ln = d3.line().x(function (v, i) { return a.X(d.k[i]); }).y(function (v) { return a.Y(v); });
      a.svg.append('path').attr('class', 'j0-line').attr('stroke', mm[2]).attr('d', ln(d.r2q));
      if (d.r2p) a.svg.append('path').attr('class', 'j0-line').attr('stroke', 'var(--c-j)').attr('stroke-width', 1.5).attr('d', ln(d.r2p));
    });
    var b = plot('[data-p="th"]', 0, 1.2, [0, 0.4, 0.8, 1.2]);
    M.forEach(function (mm) {
      var d = D[mm[0]], ln = function (arr) { return d3.line().x(function (v, i) { return b.X(d.k[i]); }).y(function (v) { return b.Y(v); })(arr); };
      b.svg.append('path').attr('fill', mm[2]).attr('fill-opacity', .15).attr('d', d3.area().x(function (v, i) { return b.X(d.k[i]); })
        .y0(function (v, i) { return b.Y(v - 2 * d.theta_pap_et[i]); }).y1(function (v, i) { return b.Y(v + 2 * d.theta_pap_et[i]); })(d.theta_pap));
      b.svg.append('path').attr('class', 'j0-line').attr('stroke', mm[2]).attr('stroke-dasharray', '5 4').attr('stroke-width', 1.5).attr('d', ln(d.theta_pap));
      b.svg.append('path').attr('class', 'j0-line').attr('stroke', mm[2]).attr('d', ln(d.theta));
    });
  };

  /* Clôture de J0 (17/11) : erreur à un pas, relative à la tranche la plus calme de chaque modèle (window.LAWMJ0C). */
  window.figLAWMJ0Geometrie = function (el) {
    if (!window.d3 || !window.LAWMJ0C) { el.innerHTML = '<p class="nofig">Figure indisponible (d3 ou données manquantes).</p>'; return; }
    injecte();
    var D = window.LAWMJ0C, M = [['a0q', 'LeHami', 'var(--c-x)'], ['b0s', 'LeWM', 'var(--c-grid)']];
    el.innerHTML = '<div class="j0-root"><div class="j0-grp">Selon la vitesse |ω| (rad/s) : erreur ÷ celle des instants les plus lents</div><div class="j0-plot" data-p="v"></div>' +
      '<div class="j0-grp">Selon l’angle (degrés, 0 = en bas, ±180 = en haut) : erreur ÷ celle du bas</div><div class="j0-plot" data-p="a"></div>' +
      '<div class="j0-leg">' + M.map(function (m) { return '<span><i style="width:18px;height:3px;background:' + m[2] + '"></i>' + m[1] + '</span>'; }).join('') + '</div></div>';
    var W = 600, H = 210, m = { l: 46, r: 12, t: 12, b: 28 }, Y0 = 0.8, Y1 = 12;
    function plot(sel, xs, labels, key) {
      var svg = d3.select(el.querySelector(sel)).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('preserveAspectRatio', 'none');
      var X = d3.scalePoint().domain(d3.range(xs.length)).range([m.l + 10, W - m.r - 10]), Y = d3.scaleLog().domain([Y0, Y1]).range([H - m.b, m.t]).clamp(true);
      labels.forEach(function (t, i) { svg.append('text').attr('class', 'j0-tick').attr('x', X(i)).attr('y', H - 9).attr('text-anchor', 'middle').text(t); });
      [1, 2, 5, 10].forEach(function (t) {
        svg.append('line').attr('class', 'j0-ax').attr('x1', m.l).attr('x2', W - m.r).attr('y1', Y(t)).attr('y2', Y(t));
        svg.append('text').attr('class', 'j0-tick').attr('x', m.l - 6).attr('y', Y(t) + 4).attr('text-anchor', 'end').text('× ' + t);
      });
      M.forEach(function (mm) {
        var v = D[mm[0]][key];
        svg.append('path').attr('class', 'j0-line').attr('stroke', mm[2]).attr('d', d3.line().x(function (d, i) { return X(i); }).y(function (d) { return Y(d); })(v));
        v.forEach(function (d, i) { svg.append('circle').attr('cx', X(i)).attr('cy', Y(d)).attr('r', 3.5).attr('fill', mm[2]).append('title').text(mm[1] + ' : × ' + d.toFixed(2)); });
      });
    }
    plot('[data-p="v"]', D.vitesse, D.vitesse, 'vitesse');
    plot('[data-p="a"]', D.angle, D.angle, 'angle');
  };
  window.figLAWMJ0Geometrie.verifier = function () { return window.LAWMJ0C ? [window.LAWMJ0C.a0q.vitesse[4], window.LAWMJ0C.b0s.vitesse[4]] : null; };
})();
