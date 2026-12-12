"""Build report.pdf from report.md.

No TeX or pandoc is needed. The script converts the Markdown to one HTML file
with print CSS (US Letter, 1 inch margins, 11 pt serif, single column) and asks
headless Chrome to print it to PDF.

    python report/build.py            # writes report/report.html and report/report.pdf

Requires the "markdown" package; "pypdf" is optional and is used only to print
on which page the references and the appendix start.
"""

import re
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "report.md"
HTML = HERE / "report.html"
PDF = HERE / "report.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Printed width of each figure as a share of the 6.5 inch text width.
WIDTHS = {
    "fig1.png": 57,
    "fig2.png": 48,
    "fig3.png": 60,
    "fig4.png": 62,
    "fig5.png": 62,
    "fig6.png": 61,
    "figA1.png": 60,
    "figA2.png": 80,
}

CSS = """
@page { size: Letter; margin: 1in; }
html { font-size: 10pt; }
body { font-family: "Times New Roman", Times, serif; font-size: 10pt; line-height: 1.1;
       margin: 0; color: #000; text-align: justify; hyphens: auto; -webkit-hyphens: auto; }
h1 { font-size: 16pt; text-align: center; margin: 0 0 4pt 0; line-height: 1.13; hyphens: none; }
p.authors, p.course { text-align: center; margin: 0; }
p.course { margin-bottom: 8pt; }
h2 { font-size: 12.5pt; margin: 6pt 0 3pt 0; }
h3 { font-size: 11pt; margin: 4pt 0 2pt 0; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; text-align: left; }
h2.abstract { text-align: center; font-size: 11pt; margin-top: 4pt; }
p { margin: 0 0 3pt 0; orphans: 2; widows: 2; }
p.abstract { margin: 0 0.35in 6pt 0.35in; font-size: 10pt; }
figure { margin: 4pt 0 6pt 0; text-align: center; break-inside: avoid; page-break-inside: avoid; }
figure img { display: block; margin: 0 auto 2pt auto; max-width: 100%; height: auto; }
figcaption, p.tablecaption { font-size: 9.5pt; line-height: 1.13; text-align: justify; }
div.tablewrap { margin: 5pt 0 7pt 0; break-inside: avoid; page-break-inside: avoid; }
p.tablecaption { margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; line-height: 1.12;
        text-align: left; hyphens: none; }
th, td { padding: 1pt 4pt; vertical-align: top; }
td { white-space: nowrap; }
thead th { border-top: 1pt solid #000; border-bottom: 0.6pt solid #000; }
tbody tr:last-child td { border-bottom: 1pt solid #000; }
h2.references ~ p { font-size: 9.5pt; text-align: left; hyphens: none; margin-bottom: 3pt;
                    padding-left: 1.7em; text-indent: -1.7em; }
h2.references, h2.appendix { break-before: page; page-break-before: always; }
h2.appendix ~ p { font-size: 10pt; text-align: justify; padding-left: 0; text-indent: 0; }
h2.appendix ~ div p.tablecaption, h2.appendix ~ figure figcaption { font-size: 9.5pt; }
"""


def to_html(text):
    body = markdown.markdown(text, extensions=["tables"])

    # Title block: the two paragraphs after the title are authors and course.
    body = re.sub(r"(</h1>\s*)<p>(.*?)</p>\s*<p>(.*?)</p>",
                  r'\1<p class="authors">\2</p>\n<p class="course">\3</p>', body, count=1, flags=re.S)
    body = re.sub(r"<h2>Abstract</h2>\s*<p>", '<h2 class="abstract">Abstract</h2>\n<p class="abstract">',
                  body, count=1)
    body = body.replace("<h2>References</h2>", '<h2 class="references">References</h2>')
    body = body.replace("<h2>Appendix</h2>", '<h2 class="appendix">Appendix</h2>')

    # A figure is an image paragraph followed by a paragraph that starts "Figure N."
    def figure(match):
        name = Path(match.group("src")).name
        width = WIDTHS.get(name, 80)
        return (f'<figure><img src="{match.group("src")}" alt="{match.group("alt")}" '
                f'style="width:{width}%"><figcaption>{match.group("cap")}</figcaption></figure>')

    body = re.sub(r'<p><img alt="(?P<alt>[^"]*)" src="(?P<src>[^"]*)"\s*/?></p>\s*'
                  r"<p>(?P<cap><strong>Figure [A-Z]?\d+\.</strong>.*?)</p>", figure, body, flags=re.S)

    # A table is a caption paragraph that starts "Table N." followed by the table itself.
    body = re.sub(r"<p>(<strong>Table [A-Z]?\d+\.</strong>.*?)</p>\s*(<table>.*?</table>)",
                  r'<div class="tablewrap"><p class="tablecaption">\1</p>\n\2</div>', body, flags=re.S)

    title = re.search(r"<h1>(.*?)</h1>", body, flags=re.S).group(1)
    return (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>{title}</title>\n'
            f"<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n")


def page_report():
    try:
        from pypdf import PdfReader
    except ImportError:
        return
    pages = [page.extract_text() or "" for page in PdfReader(str(PDF)).pages]
    print(f"pages: {len(pages)}")
    for label, pattern in (("References", r"^References\s*$"), ("Appendix", r"^Appendix\s*$")):
        for number, text in enumerate(pages, start=1):
            if re.search(pattern, text, flags=re.M):
                print(f"{label} heading is on page {number}")
                break


def main():
    HTML.write_text(to_html(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"wrote {HTML} and {PDF}")
    page_report()


if __name__ == "__main__":
    sys.exit(main())
