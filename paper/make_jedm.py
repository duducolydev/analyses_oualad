"""Génère la variante JEDM de l'article à partir de main.tex et supplementary.tex.

JEDM (Journal of Educational Data Mining) impose sa classe `jedm.cls` : une colonne,
Times 12 pt, papier letter, et surtout une bibliographie BibTeX au style ACM
(`acmtrans.bst`) et non biblatex-apa. Les commandes de citation changent donc :

    \\parencite{clé}        -> \\cite{clé}          (Auteur année) entre parenthèses
    \\parencite[note][]{clé} -> \\cite[note]{clé}
    \\textcite{clé}         -> \\citeN{clé}         Auteur (année) dans la phrase

Le corps du texte reste celui de main.tex : il n'est pas dupliqué à la main, il est
régénéré ici à chaque fois, pour que la variante JEDM suive les chiffres et les
tableaux reproduits par src/08_paper_assets.py.

JEDM place le matériel supplémentaire en annexe après les références et ne fixe
aucune limite de longueur (les articles récents font 25 à 48 pages) : le contenu de
supplementary.tex devient donc les annexes A à K du même document.

Sorties (ne pas éditer à la main, elles sont réécrites) :
    paper/jedm/body.tex      corps de l'article, Introduction -> Conclusion
    paper/jedm/appendix.tex  annexes, depuis supplementary.tex

paper/jedm/main.tex est en revanche écrit à la main : préambule, bloc de titre,
résumé, déclarations et bibliographie. Il appelle les deux fichiers ci-dessus.

Usage : python paper/make_jedm.py
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
JEDM = PAPER / "jedm"

# Texte alternatif exigé par JEDM pour chaque figure (accessibilité, \Description).
# Il décrit le *contenu* de la figure, pas son rôle : la légende s'en charge déjà.
ALT = {
    "fig:early": (
        "Four line charts of performance against the share of the presentation observed, from "
        "10 to 50 per cent. AUC rises with the window in both protocols and the two curves stay "
        "close together, the unseen-course curve a little below. Recall and precision separate: "
        "with absolute features the unseen-course model has the higher recall and the lower "
        "precision at every window, while the relative-feature curves stay close to the "
        "seen-course ones."
    ),
    "fig:transfer": (
        "Three panels, one bar per module, AAA to GGG. Panel (a): AUC is nearly the same whether "
        "the module is seen or unseen, with BBB the one visible exception. Panel (b): the share "
        "of students flagged is close to the observed at-risk rate when the module is seen, but "
        "far above it when the module is unseen, most extremely in GGG, where almost every "
        "student is flagged. Panel (c): against a common reference, the raw transferred model "
        "flags far too many students, Platt recalibration on 100 labelled students corrects most "
        "of the excess with a wide spread across draws, and relative features correct it with "
        "almost no spread."
    ),
    "fig:reliability": (
        "Reliability diagrams plotting the observed at-risk share against predicted probability. "
        "The seen-course curves sit above the diagonal throughout, a consequence of the balanced "
        "class weights. The unseen-course curves lie well below the seen-course ones, GGG most "
        "markedly: students given a high predicted probability there turn out to be at risk far "
        "less often than the model implies."
    ),
    "fig:shap": (
        "Three panels. Panel (a): Spearman correlations between the SHAP importances of the "
        "transferred and locally trained models, high in every module, so both use the same "
        "features in the same order. Panels (b) and (c): mean signed SHAP attributions by feature "
        "family for each module. The engagement and early-assessment families carry large "
        "attributions of opposite signs from one module to the next with absolute features, "
        "shifting whole cohorts up or down in predicted risk; with relative features these shifts "
        "are much smaller. Demographic and registration families contribute little either way."
    ),
    "fig:fairness": (
        "Three panels of between-group gaps with 95 per cent intervals. Panels (a) and (b): "
        "recall and false-positive-rate gaps for gender, deprivation and disability. The gaps "
        "linked to deprivation and disability are present with both feature sets, while the "
        "female-male false-positive gap is large only with absolute features. Panel (c): that "
        "same gender gap module by module. Within every individual module the gap is close to "
        "zero or negative, yet pooled over all modules it is clearly positive with absolute "
        "features, a composition effect that disappears with relative features."
    ),
    "fig:s-sequence": (
        "Three panels comparing gradient boosting and a GRU network with the random forest. "
        "Panels (a) and (b): AUC gain over the forest against the observation window, whether "
        "the module is seen or unseen. Every curve stays close to the dashed zero line, the GRU "
        "slightly above it on unseen modules. Panel (c): mean absolute flag-rate drift. All "
        "three learners drift by a similar large amount with absolute features and by a similar "
        "small amount with relative features, so the drift does not depend on the learner."
    ),
}


def lire(nom: str) -> str:
    chemin = PAPER / nom
    if not chemin.exists():
        sys.exit(f"ÉCHEC : {chemin} introuvable.")
    return chemin.read_text(encoding="utf-8")


def entre(tex: str, debut: str, fin: str, quoi: str) -> str:
    """Renvoie ce qui se trouve entre deux marqueurs, bornes exclues."""
    i = tex.find(debut)
    j = tex.find(fin, i + 1 if i >= 0 else 0)
    if i < 0 or j < 0:
        sys.exit(f"ÉCHEC : bornes de {quoi} introuvables ({debut!r} / {fin!r}).")
    return tex[i:j]


def citations(tex: str) -> str:
    """biblatex -> commandes de citation de jedm.cls (style ACM)."""
    tex = re.sub(r"\\parencite\[([^\]]*)\]\[\]\{", r"\\cite[\1]{", tex)
    if r"\parencite[" in tex:
        sys.exit("ÉCHEC : un \\parencite[...] à deux arguments optionnels n'a pas été converti.")
    tex = tex.replace(r"\textcite{", r"\citeN{")
    tex = tex.replace(r"\parencite{", r"\cite{")
    return tex


def chemins(tex: str) -> str:
    """Les tableaux sont relus depuis la copie locale jedm/generated/ (voir tableaux())."""
    return tex  # \input{generated/...} est déjà le bon chemin, relatif à jedm/


def tableaux(sources: str) -> int:
    """Copie dans jedm/generated/ les tableaux générés, adaptés à une seule colonne.

    Les tableaux de generated/ sont produits pour la version IEEE : ce sont des
    flottants `table*` (pleine largeur sur deux colonnes, 516 pt) alors que JEDM
    compose sur une seule colonne de 458 pt. Trois d'entre eux débordaient donc.
    Deux adaptations, appliquées ici et non dans src/08_paper_assets.py, qui sert
    aussi aux versions JLA et IEEE :
      - `table*` devient `table`, le seul flottant d'une classe à une colonne ;
      - le tableau est enveloppé dans l'environnement `fitwidth` défini dans
        jedm/main.tex, qui ne réduit que ceux qui dépassent de la justification et
        laisse les autres à leur taille naturelle.
    """
    (JEDM / "generated").mkdir(exist_ok=True)
    noms = sorted(set(re.findall(r"\\input\{generated/([^}]+)\}", sources)))
    for nom in noms:
        src = PAPER / "generated" / f"{nom}.tex"
        if not src.exists():
            sys.exit(f"ÉCHEC : {src} introuvable.")
        tex = src.read_text(encoding="utf-8")
        tex = renvois(tex)
        tex = tex.replace(r"\begin{table*}", r"\begin{table}").replace(r"\end{table*}", r"\end{table}")
        if r"\begin{tabular}" in tex:
            tex = tex.replace(r"\begin{tabular}", "\\begin{fitwidth}\n\\begin{tabular}")
            tex = tex.replace(r"\end{tabular}", "\\end{tabular}\n\\end{fitwidth}")
        (JEDM / "generated" / f"{nom}.tex").write_text(
            "% Copie adaptée à la colonne unique de JEDM par paper/make_jedm.py.\n"
            f"% Source : paper/generated/{nom}.tex — ne pas éditer ici.\n" + tex, encoding="utf-8")
    return len(noms)


# Le supplément devient les annexes du même document : chaque section reçoit une
# étiquette, et les renvois du corps au « supplementary material » sont réécrits.
ANNEXES = {
    "Remedies per module": "app:remedies",
    "Cohort size": "app:cohort",
    "Average precision": "app:ap",
    "Intersecting groups": "app:intersection",
    "Context descriptors associated with transfer": "app:corr",
    "Other learners and sequences": "app:sequence",
    "Target definition": "app:target",
    "Further robustness checks": "app:robustness",
    "Calibration": "app:calibration",
    "Choice of normalization": "app:normalisation",
    "Size of the labelled sample": "app:labels",
}

RENVOIS = [
    ("the supplementary material repeats the analyses with Withdrawn alone",
     r"\cref{app:target} repeats the analyses with Withdrawn alone"),
    ("every figure, table and number of the article and its supplementary material",
     "every figure, table and number of this article and its appendices"),
    (r"(Table~S8 of the supplementary material)",
     r"(\cref{tab:calibration})"),
    ("the target definition is changed (supplementary material)",
     r"the target definition is changed (\cref{app:sequence,app:target,app:robustness})"),
    # Légende du tableau 4, produite par src/08_paper_assets.py.
    ("Per-module values are given in the supplementary material.",
     r"Per-module values are given in Appendix~\ref{app:remedies}."),
]


def renvois(tex: str) -> str:
    """Réécrit les renvois au supplément, qui est désormais en annexe."""
    for avant, apres in RENVOIS:
        tex = tex.replace(avant, apres)
    return tex


def coupures(tex: str) -> str:
    """Autorise la césure des énumérations mathématiques.

    Un ensemble comme $c\\in\\{0.10,0.20,0.25,0.33,0.50\\}$ est insécable pour TeX :
    sur la colonne de 458 pt de JEDM il déborde de 2 cm, alors qu'il passe dans les
    colonnes de JLA et de l'IEEE. On ajoute un point de coupure après chaque virgule,
    invisible à l'impression.
    """
    def ajouter(m: re.Match) -> str:
        return r"\{" + m.group(1).replace(",", r",\allowbreak ") + r"\}"
    return re.sub(r"\\\{([0-9.,\s]+)\\\}", ajouter, tex)


def alt_text(tex: str, labels: set) -> str:
    """Insère le \\Description exigé par JEDM dans chaque environnement figure."""
    manquants = set(labels)
    for label in labels:
        description = ALT[label]
        motif = r"(\\begin\{figure\}[^\n]*\n\\centering\n)(\\includegraphics[^\n]*\n\\caption\{(?:[^{}]|\{[^{}]*\})*\}\n\\label\{" + re.escape(label) + r"\})"
        tex, n = re.subn(motif, r"\1\\Description{" + description + "}\n" + r"\2", tex)
        if n == 1:
            manquants.discard(label)
    if manquants:
        sys.exit(f"ÉCHEC : texte alternatif non inséré pour {sorted(manquants)} "
                 "(la structure de l'environnement figure a changé).")
    return tex


def corps() -> str:
    tex = lire("main.tex")
    # Du début de l'introduction jusqu'aux remerciements, qui sont dans main.tex.
    tex = entre(tex, r"%======================================================================" + "\n" + r"\section{Introduction}",
                r"\ifanonymous\else" + "\n" + r"\section*{Acknowledgments}", "corps de l'article")
    tex = alt_text(renvois(coupures(chemins(citations(tex)))), {"fig:early", "fig:transfer",
                                                        "fig:reliability", "fig:shap", "fig:fairness"})
    return ("% Généré par paper/make_jedm.py depuis main.tex — ne pas éditer à la main.\n"
            "% Corps de l'article : Introduction -> Conclusion.\n\n" + tex.rstrip() + "\n")


def annexes() -> str:
    tex = lire("supplementary.tex")
    tex = entre(tex, r"\section{Remedies per module}", r"\end{document}", "annexes")
    tex = alt_text(coupures(chemins(citations(tex))), {"fig:s-sequence"})
    for titre, etiquette in ANNEXES.items():
        avant = '\\section{' + titre + '}'
        if tex.count(avant) != 1:
            sys.exit(f"ÉCHEC : section d'annexe « {titre} » introuvable ou en double.")
        tex = tex.replace(avant, avant + '\\label{' + etiquette + '}')
    # Le supplément renvoyait au « Tableau 4 de l'article » : tout est désormais
    # dans le même document.
    tex = tex.replace(r"Table~4 of the article", r"Table~\ref{tab:remedies}")
    if r"of the article" in tex:
        sys.exit("ÉCHEC : un renvoi « of the article » subsiste dans les annexes.")
    return ("% Généré par paper/make_jedm.py depuis supplementary.tex — ne pas éditer à la main.\n"
            "% Annexes, placées après les références comme JEDM le demande.\n\n" + tex.rstrip() + "\n")


def main() -> None:
    if not (JEDM / "jedm.cls").exists():
        sys.exit("ÉCHEC : paper/jedm/jedm.cls manquant (modèle JEDM non installé).")
    JEDM.mkdir(exist_ok=True)
    (JEDM / "body.tex").write_text(corps(), encoding="utf-8")
    (JEDM / "appendix.tex").write_text(annexes(), encoding="utf-8")
    for nom in ("body.tex", "appendix.tex"):
        lignes = (JEDM / nom).read_text(encoding="utf-8").count("\n")
        print(f"jedm/{nom} : {lignes} lignes")
    n = tableaux((JEDM / "body.tex").read_text(encoding="utf-8")
                 + (JEDM / "appendix.tex").read_text(encoding="utf-8"))
    print(f"jedm/generated/ : {n} tableaux adaptés à une colonne")
    print("Compilation : cd paper/jedm && latexmk -pdf main.tex")


if __name__ == "__main__":
    main()
