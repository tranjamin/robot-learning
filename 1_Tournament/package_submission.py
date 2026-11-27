"""Pack the one zip you upload to TUWEL: submission/ (the two policies) + code/ (how you trained them).

384.195 Robot Learning, Tournament 1.

    python package_submission.py                      # submission/ + code/ -> <group>_tournament1.zip

Before packing it runs the referee's check on submission/ and checks that code/ has
your report (report.pdf, at most 2 pages), a README.md and your training code (.py or
.ipynb). Put into code/ everything needed to see how high.onnx and low.onnx were
trained: scripts, notebooks, configs, logs. Large checkpoints are not needed.
"""
import argparse
from pathlib import Path
import re
import sys
import zipfile

from check_submission import run_checks

MAX_CODE_BYTES = 50 * 1024 * 1024
MAX_REPORT_PAGES = 2


def pdf_pages(path):
    """Number of pages of a PDF (page objects, without a PDF library). None if it is not a PDF."""
    data = Path(path).read_bytes()
    if not data.startswith(b"%PDF"):
        return None
    try:
        import pypdf  # noqa: F401  (more robust if present)
        return len(pypdf.PdfReader(str(path)).pages)
    except Exception:
        return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--submission", default="submission")
    p.add_argument("--code", default="code")
    args = p.parse_args()
    sub, code = Path(args.submission), Path(args.code)

    report = run_checks(sub, smoke_race=False, verbose=True)
    if not report["ok"]:
        sys.exit("FAIL: fix submission/ first (see above).")
    report_pdf = code / "report.pdf"
    if not report_pdf.is_file():
        sys.exit(f"FAIL: {report_pdf} is missing: your report, at most {MAX_REPORT_PAGES} pages (algorithms, rewards, "
                 "training plots, final numbers).")
    pages = pdf_pages(report_pdf)
    if pages is None or pages == 0:
        sys.exit(f"FAIL: {report_pdf} is not a readable PDF.")
    if pages > MAX_REPORT_PAGES:
        sys.exit(f"FAIL: {report_pdf} has {pages} pages; at most {MAX_REPORT_PAGES} are allowed.")
    print(f"report.pdf: {pages} page(s), ok")
    if not (code / "README.md").is_file():
        sys.exit(f"FAIL: {code}/README.md is missing (algorithms, rewards, budget, how to reproduce, learning curves).")
    files = [f for f in code.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    if not any(f.suffix in (".py", ".ipynb") for f in files):
        sys.exit(f"FAIL: {code}/ contains no training code (.py or .ipynb).")
    size = sum(f.stat().st_size for f in files)
    if size > MAX_CODE_BYTES:
        sys.exit(f"FAIL: {code}/ is {size / 1e6:.0f} MB; keep it under {MAX_CODE_BYTES / 1e6:.0f} MB (leave out checkpoints).")

    out = Path(f"{report['group']}_tournament1.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("high.onnx", "low.onnx", "team.json"):
            zf.write(sub / name, f"submission/{name}")
        for f in files:
            zf.write(f, f"code/{f.relative_to(code).as_posix()}")
    print(f"\nWrote {out}: submission/ (high.onnx, low.onnx, team.json) + code/ ({len(files)} files). Upload it to TUWEL.")


if __name__ == "__main__":
    main()
