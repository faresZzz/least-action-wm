# Page du projet

`index.html` : page de présentation (comprendre, vérifier, suivre la progression ; base du blog).
Ouvrir avec un serveur local : `python3 -m http.server -d docs`, puis `http://localhost:8000/index.html`.

Republier l'Artifact privé (même lien, https://claude.ai/artifact/6Z5WeaMMPdHP7SfToPYcrP) :
`python3 docs/preparer_artifact.py index.html`, puis publier `docs/_artifact/index.html` à cette URL avec root = `docs`
et la même carte de fichiers (commun.css, figures/lawm-*.js, vendor/d3, vendor/katex avec ses polices woff2).

`commun.css` est une copie de `PhD_World_Models_JEPA/pages_projet/commun.css`, partagée avec la page CTE à l'origine :
les deux copies vivent maintenant chacune leur vie.
