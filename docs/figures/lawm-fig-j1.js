/* Figure de J1 (planificateurs), dessinée à partir de window.LAWMJ1 (lawm-j1-donnees.js). Dépend de d3 7.9. Préfixe CSS : j1-.
   - figLAWMJ1Tenus(el) : épisodes tenus sur 20, un panneau par planificateur, une courbe par bras (moyenne des graines + points).
   figLAWMJ1Tenus.verifier() renvoie le nombre de séries (bras|planificateur) dont une moyenne sur les graines atteint la porte. */
(function () {
  'use strict';
  var CSS = [
    '.j1-root{display:flex;flex-direction:column;gap:.6rem;min-width:0;font-family:var(--font-ui);color:var(--board-ink)}',
    '.j1-leg{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem;font-size:.72rem;color:var(--board-soft)}.j1-leg i{display:inline-block;vertical-align:middle;margin-right:.35rem}',
    '.j1-plot{background:#12151b;border:1px solid var(--board-line);border-radius:4px}.j1-plot svg{display:block;width:100%}',
    '.j1-tick{fill:var(--board-soft);font-size:11px}.j1-ax{stroke:#2a303c}.j1-ttl{fill:var(--board-ink);font-size:12px;font-weight:600}',
    '.j1-line{fill:none;stroke-width:2}.j1-ref{stroke-width:1;stroke-dasharray:2 3}.j1-reft{font-size:10px}'
  ].join('');
  function injecte() { if (document.getElementById('j1-css')) return; var s = document.createElement('style'); s.id = 'j1-css'; s.textContent = CSS; document.head.appendChild(s); }
  function absent(el) { if (window.d3 && window.LAWMJ1) return false; el.innerHTML = '<p class="nofig">Figure indisponible (d3 ou données manquantes).</p>'; return true; }
  var ORDRE = ['gd', 'cem', 'cem_lehami', 'grasp'];
  var BRAS = ['a0q', 'b0s', 'b3f'];
  var COUL = { a0q: 'var(--c-grid)', b0s: 'var(--c-x)', b3f: 'var(--c-j)', oracle: 'var(--board-soft)' };
  function moy(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }
  function serie(D, arm, pl) { var s = D.held[arm + '|' + pl]; return s && s.length ? s : null; }

  window.figLAWMJ1Tenus = function (el) {
    if (absent(el)) return; injecte();
    var D = window.LAWMJ1, H = D.H, noms = D.planners, bras = D.arms;
    var etroit = el.clientWidth < 640, nc = etroit ? 2 : 4, nl = Math.ceil(ORDRE.length / nc);
    var W = Math.max(el.clientWidth, 280), pw = W / nc, ph = 190;
    var m = { l: 40, r: 10, t: 26, b: 38 };
    var leg = BRAS.concat(['oracle']).filter(function (a) { return bras[a]; }).map(function (a) {
      return a === 'oracle' ? '<span><i style="width:22px;border-top:2px dashed ' + COUL[a] + '"></i>' + bras[a] + '</span>'
        : '<span><i style="width:10px;height:10px;border-radius:50%;background:' + COUL[a] + '"></i>' + bras[a] + '</span>';
    }).join('') + '<span><i style="width:22px;border-top:1px dotted var(--c-i)"></i>porte : ' + D.gate + ' sur 20</span>' +
      '<span><i style="width:22px;border-top:1px dotted var(--board-soft)"></i>hasard</span>';
    el.innerHTML = '<div class="j1-root"><div class="j1-leg">' + leg + '</div><div class="j1-plot"><svg height="' + (nl * ph) + '" viewBox="0 0 ' + W + ' ' + (nl * ph) + '"></svg></div></div>';
    var svg = d3.select(el).select('svg');
    var y = d3.scaleLinear().domain([0, 20]).range([ph - m.b, m.t]);
    ORDRE.forEach(function (pl, k) {
      var gx = (k % nc) * pw, gy = Math.floor(k / nc) * ph, prem = k % nc === 0;
      var x = d3.scalePoint().domain(H).range([m.l, pw - m.r]).padding(0.4);
      var g = svg.append('g').attr('transform', 'translate(' + gx + ',' + gy + ')');
      g.append('text').attr('class', 'j1-ttl').attr('x', m.l).attr('y', 15).text(noms[pl]);
      g.append('line').attr('class', 'j1-ax').attr('x1', m.l).attr('x2', pw - m.r).attr('y1', y(0)).attr('y2', y(0));
      g.append('line').attr('class', 'j1-ax').attr('x1', m.l).attr('x2', m.l).attr('y1', y(0)).attr('y2', y(20));
      y.ticks(4).forEach(function (t) { g.append('text').attr('class', 'j1-tick').attr('x', m.l - 5).attr('y', y(t) + 4).attr('text-anchor', 'end').text(t); });
      H.forEach(function (h) { g.append('text').attr('class', 'j1-tick').attr('x', x(h)).attr('y', y(0) + 14).attr('text-anchor', 'middle').text(h); });
      g.append('text').attr('class', 'j1-tick').attr('x', (m.l + pw - m.r) / 2).attr('y', ph - 6).attr('text-anchor', 'middle').text('Horizon (images)');
      if (prem) g.append('text').attr('class', 'j1-tick').attr('transform', 'translate(10,' + (y(10)) + ') rotate(-90)').attr('text-anchor', 'middle').text('Épisodes tenus sur 20');
      [[D.gate, 'var(--c-i)', 'porte : ' + D.gate + ' sur 20'], [D.plancher, 'var(--board-soft)', 'hasard']].forEach(function (r) {
        if (r[0] == null) return;
        g.append('line').attr('class', 'j1-ref').attr('x1', m.l).attr('x2', pw - m.r).attr('y1', y(r[0])).attr('y2', y(r[0])).attr('stroke', r[1]);
        g.append('text').attr('class', 'j1-tick j1-reft').attr('x', pw - m.r - 2).attr('y', y(r[0]) + (r[2] === 'hasard' ? -3 : -3)).attr('text-anchor', 'end').attr('fill', r[1]).text(r[2]);
      });
      var oracle = serie(D, 'oracle', pl);
      if (oracle) {
        var pts = oracle.map(function (v, i) { return [x(H[i]), y(moy(v))]; });
        g.append('path').attr('class', 'j1-line').attr('d', d3.line()(pts)).attr('stroke', COUL.oracle).attr('stroke-dasharray', '5 4');
      }
      BRAS.forEach(function (a, ai) {
        var s = serie(D, a, pl); if (!s) return;
        var dx = (ai - 1) * 7;
        g.append('path').attr('class', 'j1-line').attr('stroke', COUL[a])
          .attr('d', d3.line()(s.map(function (v, i) { return [x(H[i]) + dx, y(moy(v))]; })));
        s.forEach(function (vals, i) {
          vals.forEach(function (v, j) {
            var jit = ((j - (vals.length - 1) / 2) * 1.6);
            g.append('circle').attr('cx', x(H[i]) + dx + jit).attr('cy', y(v)).attr('r', 2.6).attr('fill', COUL[a]).attr('fill-opacity', .7)
              .append('title').text(bras[a] + ' · ' + noms[pl] + ' · H = ' + H[i] + ' · graine ' + j + ' : ' + v + ' sur 20');
          });
        });
      });
    });
  };

  window.figLAWMJ1Tenus.verifier = function () {
    var D = window.LAWMJ1, n = 0;
    Object.keys(D.held).forEach(function (k) {
      if (D.held[k].some(function (v) { return v.length && moy(v) >= D.gate; })) n++;
    });
    return n;
  };
})();
