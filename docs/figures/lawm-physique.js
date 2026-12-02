/* Physique partagée des figures least-action-wm : le pendule du protocole et les outils du planificateur de démonstration.
   Pendule : theta = 0 en bas, theta = pi en haut ; theta'' = -(g/L) sin theta - gamma theta' + u / (m L^2).
   Une image = 0,1 s ; un couple est tenu par blocs de 3 images (0,3 s), comme dans le protocole.
   Utilisable dans la page (window.LAWMPhys) et sous Node (module.exports) pour les contrôles. */
(function (racine) {
  'use strict';
  var G = 9.81, PI = Math.PI;
  var P = { m: 1, L: 1, g: G, gamma: 0, dtImage: 0.1, sousPas: 5, bloc: 3 };

  function acc(th, om, u, p) { return -(p.g / p.L) * Math.sin(th) - p.gamma * om + u / (p.m * p.L * p.L); }

  // Un pas RK4 de durée h.
  function rk4(s, u, h, p) {
    var t1 = s[0], w1 = s[1];
    var k1t = w1, k1w = acc(t1, w1, u, p);
    var k2t = w1 + .5 * h * k1w, k2w = acc(t1 + .5 * h * k1t, w1 + .5 * h * k1w, u, p);
    var k3t = w1 + .5 * h * k2w, k3w = acc(t1 + .5 * h * k2t, w1 + .5 * h * k2w, u, p);
    var k4t = w1 + h * k3w, k4w = acc(t1 + h * k3t, w1 + h * k3w, u, p);
    return [t1 + h / 6 * (k1t + 2 * k2t + 2 * k3t + k4t), w1 + h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)];
  }

  // Avance d'une image (0,1 s) sous le couple u.
  function image(s, u, p) {
    var h = p.dtImage / p.sousPas;
    for (var i = 0; i < p.sousPas; i++) s = rk4(s, u, h, p);
    return s;
  }

  function energie(s, p) { return .5 * p.m * p.L * p.L * s[1] * s[1] + p.m * p.g * p.L * (1 - Math.cos(s[0])); }
  function ecartHaut(th) { var d = ((th - PI) % (2 * PI) + 3 * PI) % (2 * PI) - PI; return d; } // theta - pi ramené dans [-pi, pi)
  function dansBoite(s) { return Math.abs(ecartHaut(s[0])) < 0.1 && Math.abs(s[1]) < 0.5; } // seuils du protocole

  // Déroulé d'un plan (un couple par bloc de 3 images) ; renvoie la suite des états, image par image.
  function deroule(s0, plan, p) {
    var etats = [s0.slice()], s = s0.slice();
    for (var b = 0; b < plan.length; b++) for (var k = 0; k < p.bloc; k++) { s = image(s, plan[b], p); etats.push(s); }
    return etats;
  }

  // Coût du protocole, version oracle : écart final sur (sin, cos, omega/omega0) + (lambda/N) somme (u / mgL)^2.
  function cout(s0, plan, lambda, p) {
    var etats = deroule(s0, plan, p), f = etats[etats.length - 1];
    var w0 = Math.sqrt(p.g / p.L);
    var e = Math.pow(Math.sin(f[0]) - 0, 2) + Math.pow(Math.cos(f[0]) + 1, 2) + Math.pow(f[1] / w0, 2);
    var r = 0, mgl = p.m * p.g * p.L;
    for (var b = 0; b < plan.length; b++) r += Math.pow(plan[b] / mgl, 2);
    return e / 3 + lambda * r / plan.length;
  }

  // Générateur pseudo-aléatoire reproductible (mulberry32).
  function alea(graine) {
    var a = graine >>> 0;
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  /* Planificateur de démonstration : Adam + projection dans [-umax, umax], gradient par différences centrées.
     opts : { H (images, multiple de 3), umax, lambda, departs, iters, pas, graine }.
     Renvoie le meilleur plan, son coût et l'historique du coût (meilleur départ). */
  // Version pas à pas, pour l'animer dans la page : chaque appel de iter() fait une itération d'Adam.
  function Planificateur(s0, opts, p) {
    var N = opts.H / p.bloc, umax = opts.umax, rnd = alea(opts.graine || 1), eps = 1e-3;
    var self = { departs: [], meilleur: null, fini: false, d: 0, it: 0 };
    for (var d = 0; d < opts.departs; d++) {
      var u = [];
      for (var b = 0; b < N; b++) u.push(d === 0 ? 0 : (2 * rnd() - 1) * umax); // départ 0 : plan nul
      self.departs.push({ u: u, m: new Array(N).fill(0), v: new Array(N).fill(0), hist: [] });
    }
    self.iter = function () {
      if (self.fini) return;
      var D = self.departs[self.d], u = D.u, it = ++self.it, gr = new Array(N), j;
      for (j = 0; j < N; j++) {
        var up = u.slice(), um = u.slice(); up[j] += eps; um[j] -= eps;
        gr[j] = (cout(s0, up, opts.lambda, p) - cout(s0, um, opts.lambda, p)) / (2 * eps);
      }
      for (j = 0; j < N; j++) {
        D.m[j] = .9 * D.m[j] + .1 * gr[j]; D.v[j] = .999 * D.v[j] + .001 * gr[j] * gr[j];
        var mh = D.m[j] / (1 - Math.pow(.9, it)), vh = D.v[j] / (1 - Math.pow(.999, it));
        u[j] = Math.max(-umax, Math.min(umax, u[j] - opts.pas * mh / (Math.sqrt(vh) + 1e-8))); // projection dans les bornes
      }
      D.hist.push(cout(s0, u, opts.lambda, p));
      if (it >= opts.iters) {
        var c = D.hist[D.hist.length - 1];
        if (!self.meilleur || c < self.meilleur.cout) self.meilleur = { plan: u.slice(), cout: c, hist: D.hist, depart: self.d };
        self.d++; self.it = 0;
        if (self.d >= opts.departs) self.fini = true;
      }
    };
    return self;
  }
  function planifier(s0, opts, p) { var P = Planificateur(s0, opts, p); while (!P.fini) P.iter(); return P.meilleur; }

  // Contrôleur de pompage (illustration, pas le planificateur du projet) : pousse dans le sens de la vitesse
  // tant que l'énergie manque, puis stabilise près du sommet par un retour d'état saturé.
  function pompe(s, umax, p) {
    var d = ecartHaut(s[0]);
    if (Math.abs(d) < 0.35 && Math.abs(s[1]) < 1.5) return Math.max(-umax, Math.min(umax, -14 * d - 4 * s[1]));
    var manque = 2 * p.m * p.g * p.L - energie(s, p);
    var sens = s[1] >= 0 ? 1 : -1;
    if (Math.abs(s[1]) < 1e-3) sens = 1;
    return Math.max(-umax, Math.min(umax, umax * sens * Math.max(-1, Math.min(1, 3 * manque))));
  }

  var api = { P: P, image: image, rk4: rk4, energie: energie, ecartHaut: ecartHaut, dansBoite: dansBoite,
    deroule: deroule, cout: cout, planifier: planifier, Planificateur: Planificateur, pompe: pompe, alea: alea };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else racine.LAWMPhys = api;
})(typeof window !== 'undefined' ? window : this);
