#!/usr/bin/env python3
"""Generate PDF report from REPORT.md for assignment submission.

Converts REPORT.md → HTML → PDF (via weasyprint).
Includes core screenshots from output/ directory.
"""

import os
import sys
import markdown
from weasyprint import HTML

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CSS = """
@page {
    size: A4;
    margin: 2.5cm 2cm;
    @top-center {
        content: "MelodyExtractor — 数据结构与算法B 课程大作业";
        font-size: 9pt;
        color: #666;
    }
    @bottom-center {
        content: counter(page);
        font-size: 9pt;
        color: #666;
    }
}

body {
    font-family: "Noto Sans CJK SC", "Noto Sans SC", sans-serif;
    font-size: 11pt;
    line-height: 1.7;
    color: #222;
    max-width: 100%;
}

h1 {
    font-size: 20pt;
    text-align: center;
    border-bottom: 2px solid #2c3e50;
    padding-bottom: 8px;
    margin-top: 0;
    color: #2c3e50;
}
h2 {
    font-size: 15pt;
    border-bottom: 1px solid #bdc3c7;
    padding-bottom: 4px;
    margin-top: 28px;
    color: #2c3e50;
}
h3 {
    font-size: 12.5pt;
    margin-top: 22px;
    color: #34495e;
}
h4 {
    font-size: 11pt;
    margin-top: 18px;
    color: #555;
}

p { margin: 8px 0; }

code {
    background: #f4f4f4;
    padding: 1px 4px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 9.5pt;
    border-radius: 2px;
}

pre {
    background: #f8f8f8;
    border: 1px solid #ddd;
    padding: 10px 14px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.5pt;
    line-height: 1.4;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-all;
}

pre code {
    background: none;
    padding: 0;
    font-size: inherit;
}

table {
    border-collapse: collapse;
    width: 100%;
    margin: 14px 0;
    font-size: 10pt;
}
th, td {
    border: 1px solid #ccc;
    padding: 5px 8px;
    text-align: left;
}
th {
    background: #34495e;
    color: white;
    font-weight: bold;
}
tr:nth-child(even) { background: #f9f9f9; }

blockquote {
    border-left: 3px solid #3498db;
    margin: 12px 0;
    padding: 4px 12px;
    background: #f0f7ff;
    color: #555;
}

img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 16px auto;
    border: 1px solid #ddd;
    border-radius: 4px;
}

ul, ol { margin: 8px 0; padding-left: 24px; }
li { margin: 3px 0; }

strong { color: #2c3e50; }

.screenshot-section {
    page-break-before: always;
}

.front-matter {
    text-align: center;
    margin-bottom: 30px;
}
.front-matter .title {
    font-size: 24pt;
    font-weight: bold;
    color: #2c3e50;
    margin-bottom: 6px;
}
.front-matter .subtitle {
    font-size: 13pt;
    color: #666;
    margin-bottom: 20px;
}
.front-matter .info {
    font-size: 10pt;
    color: #888;
    line-height: 2;
}

hr {
    border: none;
    border-top: 1px solid #ddd;
    margin: 20px 0;
}
"""


def md_to_html_body(md_text: str) -> str:
    """Convert markdown text to HTML body with extensions."""
    extensions = [
        "tables",
        "fenced_code",
        "codehilite",
        "toc",
    ]
    # Remove the first H1 heading (title) — we render it in the front matter.
    lines = md_text.strip().split("\n")
    body_lines = []
    skip = False
    for line in lines:
        if not skip and line.startswith("# "):
            skip = True
            continue
        if skip and line.startswith("## "):
            skip = False
        if not skip:
            body_lines.append(line)
    body_md = "\n".join(body_lines)
    return markdown.markdown(body_md, extensions=extensions)


def find_screenshots(output_dir: str) -> dict[str, str]:
    """Scan output/ for generated PNG files, return dict of label -> path."""
    screenshots = {}
    if not os.path.isdir(output_dir):
        return screenshots
    for fname in sorted(os.listdir(output_dir)):
        if fname.endswith(".png"):
            label = fname.replace("_", " ").replace(".png", "")
            screenshots[label] = os.path.join(output_dir, fname)
    return screenshots


def generate_pdf(md_path: str, output_dir: str, pdf_path: str) -> None:
    """Generate the PDF report."""
    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Extract title (first H1)
    title = "MelodyExtractor — 音频旋律与和弦提取"
    for line in md_text.strip().split("\n"):
        if line.startswith("# "):
            title = line[2:].strip()
            break

    body_html = md_to_html_body(md_text)

    # Find screenshots
    screenshots = find_screenshots(output_dir)

    # Build screenshot HTML
    screenshot_html = ""
    if screenshots:
        screenshot_html += '<div class="screenshot-section">\n'
        screenshot_html += '<h2>附录：运行截图</h2>\n'
        for label, path in screenshots.items():
            fname = os.path.basename(path)
            screenshot_html += f"<h3>{label}</h3>\n"
            screenshot_html += f'<p><img src="file://{path}" alt="{label}"></p>\n'
        screenshot_html += "</div>\n"

    # Build full HTML
    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>

<div class="front-matter">
    <div class="title">{title}</div>
    <div class="subtitle">数据结构与算法 B 课程大作业</div>
    <div class="info">
        GitHub 仓库：<a href="https://github.com/your-username/MelodyExtractor">
        https://github.com/your-username/MelodyExtractor</a><br>
        测试结果：113 passed, 1 skipped<br>
        测试音频：Candles-Sobrem (4:36)
    </div>
</div>

<hr>

{body_html}

{screenshot_html}

</body>
</html>"""

    HTML(string=full_html).write_pdf(pdf_path)
    print(f"PDF generated: {pdf_path}")


def main():
    md_path = os.path.join(PROJECT_DIR, "REPORT.md")
    output_dir = os.path.join(PROJECT_DIR, "output")
    pdf_path = os.path.join(PROJECT_DIR, "docs", "MelodyExtractor_报告.pdf")

    if not os.path.isfile(md_path):
        print(f"Error: {md_path} not found", file=sys.stderr)
        sys.exit(1)

    generate_pdf(md_path, output_dir, pdf_path)


if __name__ == "__main__":
    main()
