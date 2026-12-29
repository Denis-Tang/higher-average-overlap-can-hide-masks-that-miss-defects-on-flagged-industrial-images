"""Recompute the paper from the frozen derived data. Offline, CPU only."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ANALYSES = ("historical", "effects", "allocation", "crossed_analysis",
            "geometry_analysis", "gates", "silence", "robustness", "limits", "declines", "transitions", "conditional", "cancellation", "coverage", "crosscheck", "check_tables")
PLOTS = ("success_plot", "fig1", "fig2", "entry", "force", "fig3", "fig4", "ed1", "ed2", "ed3", "ed4", "fig5")


def run(*args):
    print(" ".join(args), flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def typeset(doc):
    pdflatex = shutil.which("pdflatex")
    if not pdflatex and os.name == "nt":
        local = Path(os.environ["LOCALAPPDATA"]) / "Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
        if local.is_file():
            pdflatex = str(local)
    if not pdflatex:
        raise SystemExit("pdflatex is required for the PDFs. Try --analysis-only for tables and figures.")
    work = ROOT / "tmp/tex"
    work.mkdir(exist_ok=True, parents=True)
    version = subprocess.check_output([pdflatex, "--version"], cwd=ROOT)
    flags = ["-disable-installer"] if b"MiKTeX" in version else []
    args = [pdflatex, *flags, "-no-shell-escape", "-interaction=nonstopmode",
            "-halt-on-error", "-output-directory=tmp/tex", doc + ".tex"]
    term = work / (doc + "-terminal.txt")
    for _ in range(3):
        with term.open("wb") as f:
            res = subprocess.run(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if res.returncode:
            raise SystemExit(term.read_text("utf8", errors="replace")[-2000:])
    log = (work / (doc + ".log")).read_text("utf8", errors="replace")
    bad = ("undefined references", "multiply defined", "Overfull", "Missing character",
           "duplicate ignored", "Label(s) may have changed", "undefined citations",
           "undefined on input line", "has been referenced but does not exist")
    problems = [s for s in log.splitlines() if any(k in s for k in bad)]
    if problems:
        raise SystemExit("\n".join(problems))
    out = ROOT / "output" / (doc + ".pdf")
    out.parent.mkdir(exist_ok=True)
    shutil.copyfile(work / out.name, out)
    print("Wrote", out.relative_to(ROOT), flush=True)


def build():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--analysis-only", action="store_true", help="Skip TeX.")
    opts.add_argument("--pdf-only", action="store_true", help="Use existing figures.")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Use Python without -O. Checks rely on assertions.")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MPLCONFIGDIR=str(ROOT / "tmp/mpl"), MPLBACKEND="Agg")
    if not args.pdf_only:
        for directory in ("archive/code", "code"):
            run("-m", "unittest", "discover", "-s", directory)
        run("archive/code/analyse.py")
        (ROOT / "figures").mkdir(exist_ok=True)
        for name in ANALYSES + PLOTS:
            run("code/" + name + ".py")
    if not args.analysis_only:
        for name in ("paper", "supplement"):
            typeset(name)


if __name__ == "__main__":
    build()
