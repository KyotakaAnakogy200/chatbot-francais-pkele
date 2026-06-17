# Chatbot français-kpele

Projet NLP complet pour traduire entre le français et le kpele de Guinée à partir des dictionnaires fournis.

## Fonctionnement

- Extraction automatique des entrées des PDF `62konoshenko.pdf` et `mandenkan-2091.pdf`.
- Construction d'un dataset bilingue dans `data/processed/dictionary_pairs.csv`.
- Entraînement d'un moteur de recherche sémantique local avec TF-IDF caractères + nearest neighbors.
- Couche conversationnelle: intentions simples, mémoire courte, suggestions, sources, phrases de service et traduction phrase par phrase.
- Interface web Flask avec texte, reconnaissance vocale navigateur et lecture vocale générée.
- Analyse automatique des audios fournis comme références de prononciation et d'alternance français -> pkele.
- Lecture vocale pour toutes les réponses via une synthèse de secours; les vocaux de l'utilisateur ne sont pas servis ni rejoués.

Le système est fiable pour les mots et expressions présents dans le dictionnaire. Il compose aussi des phrases de service et traduit les paragraphes phrase par phrase. Il ne prétend pas encore être un grand modèle génératif kpele, car les PDF ne contiennent pas un grand corpus conversationnel parallèle.

## Installation

```powershell
pip install -r requirements.txt
```

## Recréer le dataset

```powershell
python src\build_dataset.py
```

Sorties principales:

- `data/processed/dictionary_pairs.csv`
- `data/processed/sentence_pairs.csv`
- `data/processed/training_pairs_augmented.csv`
- `data/processed/fr_to_kpele.csv`
- `data/processed/kpele_to_fr.csv`
- `data/processed/dataset_summary.json`

## Extraire les phrases exemples

Les dictionnaires contiennent des exemples après le symbole `▪`. Ils sont exploités pour créer un mini-corpus de phrases:

```powershell
python src\extract_sentence_pairs.py
```

Sorties:

- `data/processed/sentence_pairs.csv`
- `data/processed/training_pairs_augmented.csv`

## Entraîner le modèle

```powershell
python src\add_service_phrases.py
python src\train_model.py
```

Sorties principales:

- `models/chatbot_model.joblib`
- `models/training_report.json`

## Lancer le chatbot

```powershell
python app.py
```

Puis ouvrir:

```text
http://127.0.0.1:5000
```

## Analyse audio pkele

Les audios fournis sont conservés dans `data/raw/audio`. Ils servent à comprendre la prononciation, le rythme et l'alternance français -> pkele. Ils ne sont pas placés dans `static`, donc le chatbot ne contient pas et ne rejoue pas la voix de l'utilisateur.

Créer les régions audio détectées:

```powershell
python src\analyze_reference_audio.py --audio data\raw\audio\reference_audio_1.mp4 --write-regions
```

Transcrire automatiquement les passages reconnus en français:

```powershell
python src\analyze_reference_audio.py --transcribe-regions --padding 0.18
```

Créer un résumé des audios analysés:

```powershell
python src\summarize_audio_references.py
```

Sorties principales:

- `data/processed/audio_regions.csv`
- `data/processed/audio_regions_2.csv`
- `data/processed/audio_turns.csv`
- `data/processed/audio_reference_summary.json`

Le bouton `Ecouter` ne lit pas les audios de l'utilisateur. Il utilise `spoken_answer`, une forme de prononciation générée depuis la réponse pkele.

## Exemples

- `comment dit-on eau en kpele` -> `yá`
- `comment dit-on eau et chien en kpele` -> `yá yílê`
- `où est le chien` -> `mí yílê` avec une note indiquant que c'est une traduction mot à mot.
- `donne-moi de l'eau` -> `hwé yá`
- `je veux manger` -> `gɛ́ ŋé mɛ̌ɛ`
- `où est le marché` -> `mí lɔ́ɠɔkpalâŋ`
- `je veux boire. donne-moi de l'eau.` -> traduction phrase par phrase.
- `j’ai épluché la banane` -> `ŋàá gwíi kàla ɓó`
- `il a marché sur mon pied` -> `àá ɓɔ́lɔɔŋ gɔ́ɠɔ mɛ̌i`
- `chien` -> `yílê; yílegòlo`
- `yílê` -> `chien`
- `bonjour` -> `é yíi ↓kpɛ́li máa̋`
- `aide` -> explication des capacités du chatbot.

## Pourquoi ce n'est pas encore exactement ChatGPT

Le chatbot se comporte maintenant davantage comme un assistant: il garde le contexte récent, comprend quelques intentions et compose des réponses. Mais ChatGPT est entraîné sur d'immenses corpus multilingues. Ici, les seules données kpele disponibles sont surtout des entrées de dictionnaire. Pour obtenir un vrai assistant génératif kpele, il faudrait ajouter un corpus de dialogues français-kpele ou brancher un grand modèle de langue externe, puis contrôler ses réponses avec le dictionnaire.

## Notes vocales

La reconnaissance vocale et la synthèse vocale sont faites par le navigateur. Le français est bien supporté. Pour le pkele, les navigateurs n'ont généralement pas de voix ni de reconnaissance natives; le chatbot produit donc une forme orale approximative à partir de la graphie pkele. Les audios de référence servent à guider cette logique, pas à être diffusés.

Les fichiers audio fournis par l'utilisateur sont stockés dans `data/raw/audio` et restent des données internes du projet.

## Données nécessaires pour une vraie traduction complète

Avec seulement des dictionnaires, le chatbot peut traduire des mots, expressions et quelques phrases composées. Pour traduire correctement un paragraphe ou une discussion complète, il faut au moins un petit corpus parallèle. Si aucun dataset public n'existe, on peut le construire progressivement à partir:

- des exemples déjà présents dans le dictionnaire;
- de phrases de service générées automatiquement à partir des entrées du dictionnaire;
- d'audios de référence analysés, sans les servir dans l'application;
- d'une validation minimale par un locuteur natif.
