"""Prépare les archives de l'article pour JLA et pour Overleaf.

Sans option : dossier de soumission anonyme (évaluation en double aveugle).
    JLA demande, pour une soumission LaTeX, le PDF et les sources. Les sources de
    main.tex et supplementary.tex contiennent les noms des auteurs dans les branches
    \\else des blocs \\ifanonymous (version finale) : elles sont retirées, l'archive
    est recompilée dans un dossier isolé et l'absence de toute information
    identifiante est vérifiée, dans les sources comme dans les PDF.
    Sortie : paper/submission/manuscript_anonymous.pdf, supplementary_anonymous.pdf,
             sources_anonymous.zip

--jedm : PDF anonyme de la variante JEDM (paper/jedm/), seul livrable que la revue
    demande — elle ne réclame pas les sources. Le corps et les annexes sont d'abord
    régénérés par make_jedm.py, le document est recompilé à neuf, puis son texte et
    ses métadonnées sont vérifiés : rien n'est livré si un identifiant fuit.
    Sortie : paper/submission/manuscript_jedm_anonymous.pdf

--overleaf : projet complet à téléverser sur Overleaf (New Project > Upload Project)
    pour la relecture par les co-auteurs. Les sources sont gardées telles quelles
    (interrupteur \\anonymoustrue / \\anonymousfalse compris), fichiers à la racine.
    Sortie : paper/submission/overleaf_project.zip

Le dossier paper/submission/ n'est pas versionné.
Usage : python paper/make_submission.py [--jedm | --overleaf]
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
FIGURES = PAPER.parent / "figures" / "en"
OUT = PAPER / "submission"

# Chaînes qui ne doivent apparaître ni dans les sources ni dans les PDF anonymes.
IDENTIFIANTS = ["Coly", "Nguer", "Touré", "Tour\\'e", "UN-CHK", "UCAD", "unchk", "ucad.edu",
                "Senegal", "Dakar", "duducoly", "analyses_oualad", "zenodo.24023694", "Doctorat"]

BLOC = re.compile(r"(?<!newif)\\ifanonymous(.*?)\\else(.*?)\\fi", re.S)


def anonymiser(tex: str) -> str:
    """Garde la branche anonyme de chaque bloc \\ifanonymous ... \\else ... \\fi."""
    if r"\anonymoustrue" not in tex:
        sys.exit("ÉCHEC : \\anonymoustrue absent, la version finale ne doit pas partir en évaluation.")
    return BLOC.sub(lambda m: m.group(1), tex)


def rassembler(dest: Path, anonyme: bool) -> list[Path]:
    """Copie dans dest tout ce qu'il faut pour compiler l'article et le supplément."""
    (dest / "generated").mkdir(parents=True)
    (dest / "figures").mkdir()
    for nom in ["main.tex", "supplementary.tex"]:
        tex = (PAPER / nom).read_text(encoding="utf-8")
        if anonyme:
            tex = anonymiser(tex)
        tex = tex.replace(r"\graphicspath{{../figures/en/}}", r"\graphicspath{{figures/}}")
        tex = tex.replace("% The IEEE version of this article is kept in ieee/main.tex.\n", "")
        (dest / nom).write_text(tex, encoding="utf-8")
        for inc in re.findall(r"\\input\{generated/([^}]+)\}", tex):
            shutil.copy(PAPER / "generated" / f"{inc}.tex", dest / "generated" / f"{inc}.tex")
        for fig in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex):
            shutil.copy(FIGURES / f"{fig}.pdf", dest / "figures" / f"{fig}.pdf")
    for nom in ["JLA_article.cls", "header.png", "references.bib"]:
        shutil.copy(PAPER / nom, dest / nom)
    return sorted(p for p in dest.rglob("*") if p.is_file())


def compiler(dossier: Path, documents=("supplementary.tex", "main.tex")):
    """Compile les documents demandés : vérifie que le dossier se suffit à lui-même."""
    for doc in documents:
        r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                            "-pdflatex=pdflatex --disable-installer %O %S", doc],
                           cwd=dossier, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        if r.returncode != 0:
            sys.exit(f"ÉCHEC : compilation de {doc} dans {dossier} (voir le .log)")


def zipper(fichiers: list[Path], racine: Path, cible: Path):
    with zipfile.ZipFile(cible, "w", zipfile.ZIP_DEFLATED) as z:
        for p in fichiers:
            z.write(p, p.relative_to(racine).as_posix())


def soumission():
    if OUT.exists():
        for p in OUT.glob("*anonymous*"):
            p.unlink()
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        fichiers = rassembler(src, anonyme=True)
        compiler(src)

        import pymupdf
        problemes = []
        for p in fichiers:
            if p.suffix in {".tex", ".bib", ".cls"}:
                texte = p.read_text(encoding="utf-8")
                problemes += [f"{p.name}: {i}" for i in IDENTIFIANTS if i in texte]
        for doc in ["main.pdf", "supplementary.pdf"]:
            pdf = pymupdf.open(src / doc)
            texte = " ".join(page.get_text() for page in pdf) + " " + " ".join(str(v) for v in pdf.metadata.values())
            problemes += [f"{doc}: {i}" for i in IDENTIFIANTS if i in texte]
            pdf.close()
        if problemes:
            sys.exit("ÉCHEC : informations identifiantes trouvées :\n  " + "\n  ".join(problemes))

        shutil.copy(src / "main.pdf", OUT / "manuscript_anonymous.pdf")
        shutil.copy(src / "supplementary.pdf", OUT / "supplementary_anonymous.pdf")
        zipper(fichiers, src, OUT / "sources_anonymous.zip")
    print(f"Dossier de soumission prêt : {OUT}")
    for nom in ["manuscript_anonymous.pdf", "supplementary_anonymous.pdf", "sources_anonymous.zip"]:
        print(f"  {nom}  ({(OUT / nom).stat().st_size / 1024:.0f} Ko)")


def identifiants_du_pdf(chemin: Path) -> list[str]:
    """Identifiants trouvés dans le texte ou les métadonnées d'un PDF."""
    try:
        import pymupdf
    except ModuleNotFoundError:
        sys.exit("ÉCHEC : pymupdf manquant, l'anonymat du PDF ne peut pas être vérifié.\n"
                 "  Lancer le script avec l'interpréteur du projet : .venv/Scripts/python.exe")
    pdf = pymupdf.open(chemin)
    texte = (" ".join(page.get_text() for page in pdf)
             + " " + " ".join(str(v) for v in pdf.metadata.values()))
    pdf.close()
    return [f"{chemin.name}: {i}" for i in IDENTIFIANTS if i in texte]


def jedm():
    """Produit le PDF anonyme de la variante JEDM et refuse de le livrer s'il fuit.

    JEDM ne demande que le PDF, contrairement à JLA qui réclame aussi les sources :
    le garde-fou porte donc sur le document produit, texte et métadonnées, et non
    sur une archive. Le corps et les annexes sont d'abord régénérés par
    make_jedm.py, pour que le PDF vérifié soit bien celui des sources courantes.
    """
    src = PAPER / "jedm"
    if not (src / "main.tex").exists():
        sys.exit("ÉCHEC : paper/jedm/main.tex introuvable (modèle JEDM non installé).")
    tex = (src / "main.tex").read_text(encoding="utf-8")
    # On ne cherche pas la chaîne n'importe où : \anonymoustrue figure aussi dans un
    # commentaire du préambule. Seule compte la ligne active, hors commentaire, et il
    # doit y en avoir exactement une.
    actif = re.findall(r"^[ \t]*\\anonymous(true|false)", tex, re.M)
    if actif != ["true"]:
        sys.exit(f"ÉCHEC : interrupteur d'anonymat de jedm/main.tex = {actif or 'absent'} ; "
                 "attendu une seule ligne active \\anonymoustrue. "
                 "La version nominative ne doit pas partir en évaluation.")

    r = subprocess.run([sys.executable, str(PAPER / "make_jedm.py")],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"ÉCHEC : make_jedm.py\n{r.stderr}")

    for suffixe in [".aux", ".bbl", ".blg", ".out", ".log", ".fdb_latexmk", ".fls", ".synctex.gz"]:
        (src / f"main{suffixe}").unlink(missing_ok=True)
    compiler(src, documents=("main.tex",))

    problemes = identifiants_du_pdf(src / "main.pdf")
    if problemes:
        sys.exit("ÉCHEC : informations identifiantes dans le PDF JEDM :\n  "
                 + "\n  ".join(problemes))

    log = (src / "main.log").read_text(encoding="utf-8", errors="replace")
    for motif, message in [("Overfull", "débordement de justification"),
                           ("undefined", "référence ou citation non résolue")]:
        n = log.count(motif)
        if n:
            print(f"  ATTENTION : {n} {message}(s) — voir jedm/main.log")

    OUT.mkdir(exist_ok=True)
    cible = OUT / "manuscript_jedm_anonymous.pdf"
    shutil.copy(src / "main.pdf", cible)
    print(f"PDF de soumission JEDM prêt : {cible}")
    print(f"  {cible.name}  ({cible.stat().st_size / 1024:.0f} Ko)")
    print("  aucune information identifiante dans le texte ni dans les métadonnées")


def bibtex_pour_overleaf(dest: Path):
    """Remplace biblatex + biber par apacite + BibTeX dans la copie Overleaf.

    L'offre gratuite d'Overleaf limite chaque compilation à 10 s ; biber et la passe
    supplémentaire de biblatex les dépassent. apacite (style APA, celui de la classe
    JLA d'origine) passe par BibTeX, bien plus rapide. Seule la copie de relecture
    change : la version soumise garde biblatex-apa (APA 7).
    """
    main = dest / "main.tex"
    tex = main.read_text(encoding="utf-8")
    avant = (r"\usepackage[style=apa,backend=biber]{biblatex}" + "\n" + r"\addbibresource{references.bib}" + "\n"
             + r"\let\cite\parencite  % citations in generated table captions follow APA style" + "\n")
    apres = (r"\usepackage{apacite}  % Overleaf copy: BibTeX instead of biber (10 s compile limit of the free plan)" + "\n"
             + r"\let\parencite\cite" + "\n" + r"\let\textcite\citeA" + "\n")
    for a, b in [(avant, apres),
                 (r"\printbibliography", r"\bibliographystyle{apacite}" + "\n" + r"\bibliography{references}")]:
        if a not in tex:
            sys.exit(f"ÉCHEC : motif introuvable dans main.tex pour la copie Overleaf : {a[:50]}")
        tex = tex.replace(a, b)
    tex = re.sub(r"\\parencite\[([^\]]*)\]\[\]\{", r"\\cite<\1>{", tex)  # biblatex [pré][] -> apacite <pré>
    tex = ("% Overleaf copy for the co-authors' review. The bibliography uses apacite + BibTeX\n"
           "% so that the free plan can compile it; the submitted version uses biblatex-apa.\n"
           "% Numbers (\\resXxx) and tables (generated/) come from the analysis code: please\n"
           "% comment rather than edit them. Compiled PDFs: compiled_article.pdf, compiled_supplement.pdf.\n"
           + tex)
    main.write_text(tex, encoding="utf-8")
    for p in (dest / "generated").glob("*.tex"):  # une citation dans une légende doit être protégée sous apacite
        t = p.read_text(encoding="utf-8")
        if r"\cite{" in t:
            p.write_text(t.replace(r"\cite{", r"\protect\cite{"), encoding="utf-8")


def overleaf():
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        fichiers = rassembler(src, anonyme=False)
        bibtex_pour_overleaf(src)
        compiler(src)
        for pdf, nom in [("main.pdf", "compiled_article.pdf"), ("supplementary.pdf", "compiled_supplement.pdf")]:
            shutil.copy(src / pdf, src / nom)  # lisibles même si Overleaf ne compile pas
            fichiers.append(src / nom)
        zipper(sorted(fichiers), src, OUT / "overleaf_project.zip")
    cible = OUT / "overleaf_project.zip"
    print(f"Projet Overleaf prêt : {cible}  ({cible.stat().st_size / 1024:.0f} Ko, {len(fichiers)} fichiers)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--overleaf", action="store_true", help="projet complet pour Overleaf")
    ap.add_argument("--jedm", action="store_true", help="PDF anonyme de la variante JEDM")
    args = ap.parse_args()
    if args.jedm:
        jedm()
    elif args.overleaf:
        overleaf()
    else:
        soumission()
