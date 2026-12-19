# Réflexion éthique

## 1. Données et droits d'auteur

- **ModelNet10** rassemble des modèles CAD collectés sur le web, qui appartiennent à leurs auteurs. Nous les utilisons uniquement pour un travail universitaire, sans les redistribuer : le dépôt contient un script de téléchargement, pas les données.
- **CO3Dv2** est publié pour un usage non commercial. Les images ne sont pas copiées dans le dépôt, et le modèle Gaussian Splatting qui en dérive n'est pas publié.
- Les sources, licences et références sont listées dans `docs/licences.md`.

## 2. Vie privée

- Une reconstruction 3D à partir de photos peut capturer des personnes, des visages, des documents ou l'intérieur d'un logement. Le sujet demande d'éviter les personnes : la scène choisie ne montre qu'un ours en peluche posé sur une moquette, sans personne ni information personnelle visible.
- CO3D est un jeu de vidéos filmées par de nombreux contributeurs chez eux. Nous avons vérifié visuellement la séquence utilisée avant de l'exploiter.
- Le projet ne collecte et ne traite aucune donnée personnelle.

## 3. Risques d'usage abusif

- **Reconstruction de lieux ou de personnes sans consentement** : la même méthode permet de reconstruire en 3D une pièce ou une personne à partir d'une simple vidéo de téléphone. Un usage responsable suppose l'accord des personnes filmées et des propriétaires des lieux.
- **Contenus 3D trompeurs** : un modèle Gaussian Splatting produit des vues très réalistes depuis des angles jamais photographiés. Ces vues sont des synthèses : elles ne doivent pas être présentées comme des photographies réelles. Dans ce projet, les rendus sont toujours désignés comme tels et comparés aux vraies photos.
- **Formes générées** : le VAE produit des formes simples et floues de meubles, sans risque particulier. Nous avons vérifié qu'il ne recopie pas les objets d'entraînement (distances générés → entraînement et générés → test presque égales, notebook 03).

## 4. Biais et limites

- Trois catégories seulement (chaise, table, lit), avec des effectifs inégaux (600, 392, 515) : les chaises, plus nombreuses, sont mieux couvertes (41 % contre 29 % et 26 %). Les meubles de ModelNet reflètent surtout les modèles disponibles en ligne, pas la diversité réelle du mobilier.
- Une seule scène reconstruite : les chiffres de qualité et de compression ne valent que pour elle.
- Nous rapportons aussi les résultats négatifs (effondrement de l'espace latent, gaussienne ajustée sans gain, élagage peu efficace) et les limites des mesures (la distance de Chamfer favorise les formes floues), pour ne pas surestimer les résultats.

## 5. Coût de calcul

Tout le projet tient sur un GPU T4 gratuit (Colab), sous la limite de 12 Go de mémoire : quelques minutes par modèle de génération, 18 minutes pour l'entraînement Gaussian Splatting (pic de 0,42 Go), environ 15 minutes de compilation CUDA par session. La compression étudiée (jusqu'à ×17 sur la taille) va dans le sens d'un usage plus sobre : un modèle plus léger se stocke, se transmet et s'affiche avec moins de ressources.
