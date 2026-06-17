from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PDF = ROOT_DIR / "rapport_final_chatbot_francais_pkele.pdf"
OUTPUT_MD = ROOT_DIR / "rapport_final_chatbot_francais_pkele.md"
FONT_REGULAR = Path("C:/Windows/Fonts/segoeui.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/segoeuib.ttf")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def dataset_stats() -> dict[str, object]:
    summary = load_json(ROOT_DIR / "data" / "processed" / "dataset_summary.json")
    training = pd.read_csv(ROOT_DIR / "data" / "processed" / "training_pairs_augmented.csv", encoding="utf-8")
    sentences = pd.read_csv(ROOT_DIR / "data" / "processed" / "sentence_pairs.csv", encoding="utf-8")
    report = load_json(ROOT_DIR / "models" / "training_report.json")
    audio = load_json(ROOT_DIR / "data" / "processed" / "audio_reference_summary.json")
    return {
        "dictionary_rows": summary.get("rows", 0),
        "unique_kpele": summary.get("unique_kpele_terms", 0),
        "unique_french": summary.get("unique_french_terms", 0),
        "training_rows": len(training),
        "sentence_rows": len(sentences),
        "training_examples": report.get("training_examples", 0),
        "metrics": report.get("metrics", {}),
        "audio": audio,
    }


def pct(value: float) -> str:
    return f"{value * 100:.1f} %"


def build_markdown(stats: dict[str, object]) -> str:
    metrics = stats["metrics"]
    audio = stats["audio"]
    audio_summaries = audio.get("summaries", [])
    audio_lines = []
    for index, item in enumerate(audio_summaries, start=1):
        audio_lines.append(
            f"- Audio {index}: {item.get('regions', 0)} régions détectées, "
            f"{item.get('recognized_french_regions', 0)} régions reconnues comme français, "
            f"{item.get('probable_kpele_or_unrecognized_regions', 0)} régions probables pkele ou non reconnues."
        )

    fr_known = metrics.get("fr_to_kpele", {}).get("known_lookup", {})
    fr_template = metrics.get("fr_to_kpele", {}).get("template_holdout", {})
    kp_known = metrics.get("kpele_to_fr", {}).get("known_lookup", {})
    kp_template = metrics.get("kpele_to_fr", {}).get("template_holdout", {})

    return f"""# Rapport de projet - Chatbot de service français-pkele

Projet de Deep Learning / NLP

Date de génération: {datetime.now().strftime("%d/%m/%Y")}

## Plan du rapport

1. Etude préalable
2. Analyse des besoins fonctionnels et non fonctionnels
3. Conception
4. Etude technique
5. Réalisation
6. Conclusion
7. Bibliographie

# Chapitre 1 - Etude préalable

## 1.1 Contexte général

Le projet consiste à réaliser un chatbot de service bilingue capable de traduire entre le français et le pkele, langue maternelle de l'utilisateur. Le besoin naît d'une situation fréquente dans les langues peu dotées: il existe des dictionnaires et des ressources écrites, mais peu ou pas de corpus parallèles modernes, peu de ressources audio annotées, et aucun système de reconnaissance vocale ou de synthèse vocale réellement adapté à la langue.

Le chatbot doit donc répondre à deux objectifs complémentaires. Le premier objectif est linguistique: exploiter les dictionnaires fournis pour construire un corpus français-pkele et pkele-français utilisable par un moteur de traduction. Le second objectif est applicatif: fournir une interface simple de service, capable de recevoir un mot, une phrase ou un petit paragraphe, puis de produire une réponse textuelle et vocale.

## 1.2 Problématique

Le problème principal est que le projet vise un comportement proche d'un assistant conversationnel, mais les données disponibles ne correspondent pas à un grand corpus de dialogues. Les deux PDF fournis sont des dictionnaires. Ils contiennent des entrées lexicales, des gloses, un index français-pkele et des exemples, mais ils ne suffisent pas pour entraîner un modèle neuronal de traduction de type Transformer de manière fiable.

Les audios fournis par l'utilisateur sont utiles pour comprendre la prononciation et l'alternance français -> pkele, mais ils ne constituent pas un dataset vocal annoté complet. Le choix technique a donc été de ne pas faire semblant d'avoir un vrai modèle ASR/TTS pkele. Les audios sont utilisés comme références internes d'analyse, tandis que le chatbot ne les sert pas et ne rejoue pas la voix de l'utilisateur.

## 1.3 Objectifs du projet

- Construire un dataset bilingue à partir des deux dictionnaires fournis.
- Traduire dans les deux sens: français -> pkele et pkele -> français.
- Supporter les mots, expressions, phrases de service et petits paragraphes.
- Afficher la réponse textuelle, le niveau de confiance, les alternatives et les sources.
- Fournir une lecture vocale pour les réponses, sans intégrer la voix de l'utilisateur dans l'application.
- Analyser les audios comme références de prononciation, non comme contenu public.
- Documenter clairement les limites scientifiques liées au manque de corpus parallèle et de corpus vocal pkele annoté.

## 1.4 Contraintes et difficultés

- Absence de dataset public français-pkele exploitable directement.
- Données initiales sous forme de PDF, donc nécessité d'extraction et de nettoyage.
- Présence de caractères pkele avec tons et symboles particuliers.
- Polysémie: un mot français peut correspondre à plusieurs traductions pkele selon le contexte.
- Audios non annotés: il n'existe pas de délimitation officielle entre chaque segment français et pkele.
- Reconnaissance vocale pkele non disponible dans les navigateurs et bibliothèques standard.
- Synthèse vocale pkele non disponible nativement.
- Nécessité de produire un système utilisable malgré des ressources linguistiques limitées.

# Chapitre 2 - Analyse des besoins fonctionnels et non fonctionnels

## 2.1 Acteurs

- Utilisateur final: saisit un mot, une phrase ou un paragraphe et reçoit une traduction.
- Locuteur/validateur pkele: peut vérifier la qualité linguistique des traductions proposées.
- Développeur/administrateur: reconstruit le dataset, réentraîne le modèle et analyse de nouveaux audios.

## 2.2 Besoins fonctionnels

- Choisir automatiquement ou manuellement le sens de traduction.
- Traduire du français vers le pkele.
- Traduire du pkele vers le français.
- Accepter une saisie textuelle.
- Accepter une saisie vocale française via l'API vocale du navigateur.
- Traduire les phrases de service fréquentes: salutation, demande d'eau, demande d'orientation, question simple.
- Traduire les petits paragraphes phrase par phrase.
- Afficher les alternatives quand plusieurs traductions existent.
- Afficher les sources des réponses issues du dictionnaire.
- Produire une lecture vocale générée à partir de la réponse.
- Analyser les audios fournis en interne sans les exposer dans l'interface.

## 2.3 Besoins non fonctionnels

- Confidentialité: les audios de l'utilisateur ne doivent pas être servis par l'application.
- Maintenabilité: séparation claire entre extraction, entraînement, chatbot, interface et analyse audio.
- Robustesse: le chatbot doit répondre même lorsqu'une traduction complète n'existe pas.
- Traçabilité: les réponses doivent mentionner les sources et les niveaux de confiance.
- Portabilité: application locale Flask, exploitable sur un poste Windows.
- Performance: réponse rapide grâce à un modèle de recherche vectorielle léger.
- Qualité linguistique: conservation des caractères pkele et des tons dans les données.

## 2.4 Données manipulées

- Dictionnaires PDF: 62konoshenko.pdf et mandenkan-2091.pdf.
- Dataset extrait: {stats['dictionary_rows']} paires bilingues.
- Termes pkele uniques: {stats['unique_kpele']}.
- Entrées françaises uniques: {stats['unique_french']}.
- Phrases exemples extraites: {stats['sentence_rows']}.
- Dataset enrichi final: {stats['training_rows']} paires.
- Exemples d'entraînement générés: {stats['training_examples']}.

# Chapitre 3 - Conception

## 3.1 Architecture générale

L'architecture suit une séparation en cinq couches:

1. Couche données: PDF, CSV extraits, audios de référence, rapports d'analyse.
2. Couche NLP: nettoyage, normalisation Unicode, extraction des paires bilingues et phrases exemples.
3. Couche modèle: vectorisation TF-IDF par n-grammes de caractères et recherche de plus proches voisins.
4. Couche chatbot: détection du sens, recherche exacte, recherche approchée, règles de phrases de service, traduction phrase par phrase.
5. Couche interface: application Flask et interface web avec texte, micro et lecture vocale générée.

## 3.2 Conception du pipeline de données

Le pipeline commence par l'extraction du texte des PDF avec pypdf. Les entrées sont nettoyées afin de supprimer les en-têtes, les numéros de page et les éléments parasites. Les scripts identifient ensuite les formes pkele, les gloses françaises et l'index français-pkele. Les exemples présents dans le dictionnaire sont extraits séparément afin d'enrichir le dataset avec des phrases complètes.

Les données sont sauvegardées dans data/processed sous plusieurs formes: dictionary_pairs.csv, sentence_pairs.csv, training_pairs_augmented.csv, fr_to_kpele.csv et kpele_to_fr.csv.

## 3.3 Conception du moteur de traduction

Le moteur combine plusieurs stratégies:

- recherche exacte dans les index français et pkele;
- recherche approchée par TF-IDF caractères et nearest neighbors;
- traduction mot à mot lorsque la phrase complète n'existe pas;
- patrons de phrases de service: je veux, donne-moi, où est;
- désambiguïsation simple par contexte à partir des entrées brutes du dictionnaire;
- découpage des paragraphes en unités de traduction.

Cette conception est adaptée à la rareté des données. Elle évite d'entraîner un modèle génératif profond sur un corpus insuffisant, ce qui produirait des hallucinations linguistiques.

## 3.4 Conception de la voix

La réponse vocale est générée depuis le texte produit par le chatbot. Pour le français, le navigateur utilise une voix française standard. Pour le pkele, un champ spoken_answer est généré: il transforme les caractères pkele en une forme plus lisible par la synthèse vocale du navigateur. Cette voix reste approximative, mais elle garantit qu'une réponse vocale existe pour tous les mots issus du dictionnaire.

Les audios fournis ne sont pas exposés. Ils sont placés dans data/raw/audio et analysés uniquement comme références internes.

# Chapitre 4 - Etude technique

## 4.1 Technologies utilisées

- Python 3.13 pour les scripts NLP, l'entraînement et l'application.
- Flask pour le serveur web local.
- pandas pour la manipulation des datasets.
- pypdf pour l'extraction des PDF.
- scikit-learn pour TF-IDF et NearestNeighbors.
- joblib pour la sérialisation du modèle.
- SpeechRecognition pour la transcription française partielle des audios de référence.
- imageio-ffmpeg pour convertir les fichiers audio en WAV.
- HTML, CSS et JavaScript pour l'interface utilisateur.
- Web Speech API du navigateur pour la saisie vocale française et la lecture vocale.

## 4.2 Justification du modèle

Un modèle seq2seq ou Transformer de traduction nécessiterait des milliers ou millions de phrases parallèles français-pkele. Ici, les ressources disponibles sont principalement lexicales. Le choix d'un modèle de recherche sémantique par n-grammes de caractères est donc plus fiable. Il permet de retrouver des mots et expressions proches, de gérer les caractères pkele et de fonctionner avec un dataset relativement réduit.

## 4.3 Résultats d'entraînement

- Français -> pkele, recherche connue top-1: {pct(fr_known.get('top1_exact', 0))}.
- Français -> pkele, recherche connue top-3: {pct(fr_known.get('top3_exact', 0))}.
- Français -> pkele, formulations de question top-3: {pct(fr_template.get('top3_exact', 0))}.
- Pkele -> français, recherche connue top-1: {pct(kp_known.get('top1_exact', 0))}.
- Pkele -> français, recherche connue top-3: {pct(kp_known.get('top3_exact', 0))}.
- Pkele -> français, formulations de question top-3: {pct(kp_template.get('top3_exact', 0))}.

Les performances sur vocabulaire totalement absent restent faibles. Ce résultat est attendu: un dictionnaire ne permet pas de deviner correctement un mot ou une structure jamais vue.

## 4.4 Analyse des audios de référence

Les audios sont analysés avec détection de régions vocales par énergie RMS. Une transcription française automatique est ensuite tentée pour identifier les segments qui ressemblent à du français. Les régions non reconnues sont considérées comme pkele probable ou comme segments trop courts/non reconnus.

{chr(10).join(audio_lines)}

Ces résultats ont confirmé que les audios sont utiles pour comprendre la structure français -> pkele, mais insuffisants pour entraîner un vrai modèle vocal pkele sans annotations manuelles complètes.

## 4.5 Sécurité et confidentialité

Les vocaux de l'utilisateur ont été retirés du dossier static. Ils sont conservés dans data/raw/audio, qui sert au traitement interne. L'interface ne contient aucun lecteur audio des fichiers utilisateur et l'API ne renvoie aucun extrait vocal. Cette décision respecte la consigne de ne pas intégrer la voix de l'utilisateur dans le chatbot.

# Chapitre 5 - Réalisation

## 5.1 Organisation du projet

- app.py: serveur Flask et routes principales.
- src/build_dataset.py: extraction des dictionnaires PDF.
- src/extract_sentence_pairs.py: extraction des phrases exemples.
- src/add_service_phrases.py: ajout de phrases de service sûres.
- src/train_model.py: entraînement du modèle bilingue.
- src/chatbot.py: logique de traduction, contexte, intentions et réponse.
- src/pronunciation.py: génération de spoken_answer pour la lecture vocale.
- src/analyze_reference_audio.py: analyse interne des audios.
- src/summarize_audio_references.py: synthèse des audios analysés.
- templates/index.html: interface web.
- static/app.js et static/style.css: interaction, micro, lecture vocale et mise en forme.

## 5.2 Réalisation du dataset

Le dataset initial a été obtenu automatiquement à partir des dictionnaires. Les doublons ont été supprimés et les caractères pkele ont été conservés en Unicode. Les exemples du dictionnaire ont été ajoutés pour améliorer la traduction de phrases. Enfin, des phrases de service sûres ont été injectées afin de mieux répondre aux usages du chatbot.

## 5.3 Réalisation du chatbot

Le chatbot suit l'ordre de décision suivant:

1. Détection automatique du sens de traduction.
2. Nettoyage de la requête.
3. Traduction de paragraphes phrase par phrase si nécessaire.
4. Gestion des intentions simples.
5. Recherche exacte dans le dictionnaire.
6. Application des phrases de service.
7. Traduction composée mot à mot.
8. Recherche approchée par modèle TF-IDF.
9. Réponse de secours si aucune correspondance fiable n'est trouvée.

## 5.4 Réalisation de la lecture vocale

La lecture vocale est disponible pour toutes les réponses. Pour le français, la voix du navigateur est utilisée. Pour le pkele, le backend fournit spoken_answer. Exemple:

- Texte pkele: gɛ́ ŋé gbéle
- Forme vocale générée: ge nge gbele

Cette solution n'est pas une vraie synthèse vocale pkele, mais elle évite l'absence totale de voix et respecte la contrainte de ne pas rejouer la voix utilisateur.

## 5.5 Tests réalisés

- Compilation Python des modules.
- Vérification JavaScript avec node --check.
- Test de l'API /api/health.
- Test de traduction de mots: chien, eau, livre, marché.
- Test de phrases: je veux boire, donne-moi de l'eau, où est le marché.
- Test de paragraphe: donne-moi de l'eau. où est le marché ?
- Vérification que l'interface ne contient aucun tag audio et aucune référence à static/audio.

## 5.6 Difficultés rencontrées et solutions

- Extraction PDF imparfaite: mise en place de règles de nettoyage et déduplication.
- Manque de corpus parallèle: choix d'un modèle de recherche plutôt qu'un modèle génératif profond.
- Polysémie: affichage des alternatives et ajout d'une sélection contextuelle simple.
- Prononciation pkele: génération d'un champ spoken_answer et conservation des audios comme références internes.
- Reconnaissance vocale pkele absente: limitation documentée; la saisie vocale fiable reste surtout française.
- Risque de confusion autour des audios: les fichiers ont été déplacés hors de static et ne sont plus servis.

## 5.7 Exemples de fonctionnement

- chien -> yílê; yílegòlo
- eau -> yá
- je veux boire -> gɛ́ ŋé gbéle
- donne-moi de l'eau -> hwé yá
- où est le marché -> mí lɔ́ɠɔkpalâŋ
- yílê -> chien

# Conclusion

Le projet a permis de construire un chatbot de service français-pkele fonctionnel à partir de ressources limitées. Les dictionnaires ont été transformés en dataset exploitable, enrichi par des phrases exemples et des phrases de service. Le modèle entraîné permet une traduction dans les deux sens, avec sources, alternatives, confiance et lecture vocale générée.

La principale limite reste l'absence d'un vrai corpus parallèle et d'un corpus vocal pkele annoté. Malgré cela, le projet fournit une base solide, honnête et évolutive. Les prochaines améliorations consisteraient à valider davantage de phrases avec un locuteur natif, construire un corpus parallèle de dialogues de service, puis envisager un modèle neuronal plus avancé seulement lorsque les données seront suffisantes.

# Bibliographie

- Konoshenko, M. Dictionnaire kpele/français fourni sous forme de PDF: 62konoshenko.pdf.
- Document mandenkan-2091.pdf fourni pour le projet.
- Supports de cours et travaux pratiques NLP/Deep Learning fournis dans le cadre du module.
- Documentation scikit-learn: TF-IDF Vectorizer et NearestNeighbors.
- Documentation Flask: développement d'applications web Python.
- Documentation Web Speech API: reconnaissance vocale et synthèse vocale côté navigateur.
- Documentation SpeechRecognition et imageio-ffmpeg pour l'analyse audio.
"""


def register_fonts() -> tuple[str, str]:
    regular = "SegoeUI"
    bold = "SegoeUI-Bold"
    if FONT_REGULAR.exists():
        pdfmetrics.registerFont(TTFont(regular, str(FONT_REGULAR)))
    else:
        regular = "Helvetica"
    if FONT_BOLD.exists():
        pdfmetrics.registerFont(TTFont(bold, str(FONT_BOLD)))
    else:
        bold = "Helvetica-Bold"
    return regular, bold


def make_styles(regular: str, bold: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName=bold,
            fontSize=22,
            leading=28,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=18,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName=regular,
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "Heading1",
            parent=base["Heading1"],
            fontName=bold,
            fontSize=17,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=14,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "Heading2",
            parent=base["Heading2"],
            fontName=bold,
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#1e293b"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=10.2,
            leading=14,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=10.2,
            leading=14,
            leftIndent=14,
            firstLineIndent=-8,
            spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#64748b"),
        ),
    }


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    text = escape(text)
    text = re.sub(r"`([^`]+)`", r"<font name='SegoeUI-Bold'>\1</font>", text)
    return Paragraph(text, style)


def markdown_to_story(markdown: str, styles: dict[str, ParagraphStyle]) -> list:
    story = []
    first_h1 = True
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 0.12 * cm))
            continue
        if line.startswith("# "):
            if first_h1:
                story.append(paragraph(line[2:], styles["title"]))
                first_h1 = False
            else:
                story.append(PageBreak())
                story.append(paragraph(line[2:], styles["h1"]))
            continue
        if line.startswith("## "):
            story.append(paragraph(line[3:], styles["h2"]))
            continue
        if line.startswith("- "):
            story.append(paragraph("• " + line[2:], styles["bullet"]))
            continue
        if re.match(r"^\d+\. ", line):
            story.append(paragraph(line, styles["bullet"]))
            continue
        story.append(paragraph(line, styles["body"]))
    return story


def add_metrics_table(story: list, stats: dict[str, object], styles: dict[str, ParagraphStyle]) -> None:
    metrics = stats["metrics"]
    rows = [
        ["Direction", "Evaluation", "Top-1", "Top-3"],
        [
            "Français -> pkele",
            "Recherche connue",
            pct(metrics["fr_to_kpele"]["known_lookup"]["top1_exact"]),
            pct(metrics["fr_to_kpele"]["known_lookup"]["top3_exact"]),
        ],
        [
            "Français -> pkele",
            "Formulations de question",
            pct(metrics["fr_to_kpele"]["template_holdout"]["top1_exact"]),
            pct(metrics["fr_to_kpele"]["template_holdout"]["top3_exact"]),
        ],
        [
            "Pkele -> français",
            "Recherche connue",
            pct(metrics["kpele_to_fr"]["known_lookup"]["top1_exact"]),
            pct(metrics["kpele_to_fr"]["known_lookup"]["top3_exact"]),
        ],
        [
            "Pkele -> français",
            "Formulations de question",
            pct(metrics["kpele_to_fr"]["template_holdout"]["top1_exact"]),
            pct(metrics["kpele_to_fr"]["template_holdout"]["top3_exact"]),
        ],
    ]
    table = Table(rows, colWidths=[4.2 * cm, 5.2 * cm, 2.6 * cm, 2.6 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (-1, 0), "SegoeUI-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "SegoeUI"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    story.append(paragraph("Tableau récapitulatif des métriques du modèle", styles["h2"]))
    story.append(table)
    story.append(Spacer(1, 0.3 * cm))


def on_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("SegoeUI", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(2 * cm, 1.2 * cm, "Rapport final - Chatbot français-pkele")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    stats = dataset_stats()
    markdown = build_markdown(stats)
    OUTPUT_MD.write_text(markdown, encoding="utf-8")

    regular, bold = register_fonts()
    styles = make_styles(regular, bold)
    story = markdown_to_story(markdown, styles)

    insert_at = next(
        (index for index, item in enumerate(story) if isinstance(item, Paragraph) and "Résultats d" in item.getPlainText()),
        None,
    )
    if insert_at is not None:
        metrics_story: list = []
        add_metrics_table(metrics_story, stats, styles)
        story[insert_at + 5:insert_at + 5] = metrics_story

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Rapport final - Chatbot français-pkele",
        author="Projet Deep Learning NLP",
    )
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print({"pdf": str(OUTPUT_PDF), "markdown": str(OUTPUT_MD)})


if __name__ == "__main__":
    main()
