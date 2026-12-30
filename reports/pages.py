"""Build the static GitHub Pages site from the checked-in, self-contained reports."""
import gzip
from pathlib import Path
import re
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "_site"
MARKER = b"<script>const DATA="
SMALL_BUDGET = 230_000_000
COMPRESSED_BUDGET = 640_000_000


def publish_links(html, page):
    """Copy the source files linked from this page, limiting output to the checkout."""
    for url in re.findall(r'href="([^"]+)"', html):
        if url.startswith(("https:", "http:", "#")):
            continue
        path = (ROOT / page.parent / url.split("#")[0]).resolve().relative_to(ROOT)
        if not (ROOT / path).is_file():
            raise FileNotFoundError(f"{page} links to missing {path}")
        if path.suffix == ".html":
            continue
        if path.suffix not in {".md", ".py", ".cpp", ".json", ".txt"}:
            raise ValueError(f"Check unexpected link from {page} to {path}")
        if not (SITE / path).exists():
            (SITE / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, SITE / path)


def publish_index(repo, commit):
    index = Path("index.html")
    html = (ROOT / index).read_text()
    # Binary reproduction archives stay local. Link to matching source snapshots.
    html = re.sub(r'<details><summary>Reproduce [^<]+</summary><p>[^<]*'
                  r'(<a href="releases/[^"]+">[^<]+</a>).*?</details>',
                  r'<p>\1</p>', html, flags=re.S)
    html = re.sub(r'<a href="releases/pm7-(\d+)\.zip">[^<]+</a>',
                  rf'<a href="https://github.com/{repo}/tree/{commit}/experiments/\1">'
                  r'Experiment \1 source</a>', html)
    publish_links(html, index)
    # Reuse the notebook's existing header mark as the site's icon.
    logo = re.search(r'<svg .*?</svg>', html, re.S).group()
    (SITE / "icon.svg").write_text(logo.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1))
    html = html.replace("</head>", '<link rel="icon" href="icon.svg"></head>', 1)
    (SITE / index).write_text(html)
    return {Path(p) for p in re.findall(r'href="(experiments/\d+/report\.html)"', html)}


def publish_report(page, source, compress_limit):
    raw = (ROOT / page).read_bytes()
    prefix, marker, tail = raw.partition(MARKER)
    data, delimiter, script = tail.partition(b";\n")
    if not marker or not delimiter or not data.startswith(b'{"rows":'):
        raise ValueError(f"Missing report data in {page}. Check the template and Git LFS checkout.")
    directory = SITE / page.parent
    directory.mkdir(parents=True, exist_ok=True)
    html = prefix.decode().replace(
        '<a href="results.json">Results JSON</a>',
        f'<a id="plot-download" hidden href="#" download="pm7-{page.parent.name}.json">'
        'Report data (JSON)</a>')
    publish_links(html, page)
    html = html.replace("</head>", '<link rel="icon" href="../../icon.svg"></head>', 1)
    helper = '<script src="../../pages.js"></script>'
    used = 0
    if source is None:
        output = (html + helper).encode() + marker + data + b";\nenableDownload(DATA);\n" + script
    else:
        # Host the largest payloads (including LFS files) locally on Pages.
        if compress_limit:
            packed = gzip.compress(data, compresslevel=1, mtime=0)
            if len(packed) <= compress_limit:
                source = "plots.gzdata"
                (directory / source).write_bytes(packed)
                used = len(packed)
        if not used and len(raw) >= 100 * 1024**2:
            raise ValueError(f"No local space for LFS payload {page}")
        html = html.replace('<main>', '<main><p id="plot-status" role="status">'
                            'Loading interactive plots…</p>', 1)
        code, end, footer = script.rpartition(b"</script>")
        if not end:
            raise ValueError(f"Missing closing script in {page}")
        output = ((html + helper + f'<script>loadReport("{source}", function(DATA) {{\n').encode()
                  + code + b"\n});</script>" + footer)
    (SITE / page).write_bytes(output)
    return used


def build(repo, commit):
    SITE.mkdir()
    shutil.copyfile(ROOT / "reports/pages.js", SITE / "pages.js")
    linked = publish_index(repo, commit)
    reports = {p.relative_to(ROOT) for p in ROOT.glob("experiments/*/report.html")}
    if linked != reports:
        raise ValueError(f"Index and report paths disagree: {linked ^ reports}")
    remaining = SMALL_BUDGET
    large = []
    for page in sorted(reports, key=lambda p: ((ROOT / p).stat().st_size, p)):
        size = (ROOT / page).stat().st_size
        if size <= remaining:
            publish_report(page, None, 0)
            remaining -= size
        else:
            large.append(page)
    budget = COMPRESSED_BUDGET
    local = 0
    for page in reversed(large):
        source = f"https://raw.githubusercontent.com/{repo}/{commit}/{page}"
        used = publish_report(page, source, budget)
        if used:
            local += 1
            budget -= used
        else:
            # Do not keep trying to fill the last few bytes.
            budget = 0
    total = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    print(f"{len(reports)} reports: {len(reports)-len(large)} inline, "
          f"{local} compressed, {len(large)-local} from GitHub. Site: {total:,} bytes.")
    if total >= 980_000_000:
        raise ValueError("Reduce the inline or compressed data budget before deploying.")


if __name__ == "__main__":
    build(*sys.argv[1:])
