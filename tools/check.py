"""Check the site from the repository root. Python 3.9+, standard library only."""
import argparse
import hashlib
import re
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
public = root / "public"
parser = argparse.ArgumentParser()
parser.add_argument("--release", help="Compare all files to the named manifest, e.g. v1.0.0")
parser.add_argument("--restore", type=Path, help="Restore missing MP4 and APK files from a release ZIP")
args = parser.parse_args()
errors = []


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def local_path(name):
    p = (root / name).resolve()
    if public.resolve() not in p.parents:
        raise ValueError("Outside public directory: " + name)
    return p


if args.restore and not args.release:
    parser.error("--restore also requires --release")
if args.release:
    if not re.fullmatch(r"v\d+\.\d+\.\d+", args.release):
        parser.error("Use a release version such as v1.0.0")
    manifest = root / "docs/releases" / (args.release + ".sha256")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        expected[name] = sha
    if args.restore:
        with zipfile.ZipFile(args.restore) as archive:
            for name, sha in expected.items():
                dest = local_path(name)
                if dest.exists() or dest.suffix not in {".apk", ".mp4"}:
                    continue
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != sha:
                    sys.exit("Archive checksum mismatch: " + name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as stream:
                    stream.write(data)
    for name, sha in expected.items():
        f = local_path(name)
        if not f.is_file():
            errors.append("Missing release file: " + name)
            continue
        with f.open("rb") as stream:
            if digest(stream) != sha:
                errors.append("Different from release: " + name)
    for p in public.rglob("*"):
        if p.is_file() and p.relative_to(root).as_posix() not in expected:
            errors.append("Extra release file: " + str(p))
    print("Checked", len(expected), "files in", args.release)


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = False
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.title |= tag == "title"
        if a.get("id"):
            self.ids.add(a["id"])


pages = {}
for f in public.rglob("*.html"):
    page = Page()
    page.feed(f.read_text(encoding="utf-8"))
    pages[f.relative_to(public).as_posix()] = page
    if not page.title:
        errors.append("Missing title: " + str(f))

domain = "dist.org"
if "index.html" not in pages:
    errors.append("Missing homepage")
for f in [root / "README.md", root / "CHANGELOG.md", root / "CONTRIBUTING.md", *root.glob("docs/**/*.md")]:
    text = f.read_text(encoding="utf-8")
    for link in re.findall(r'(?:\]\(|(?:src|href)=")([^")\s]+)', text):
        dest = urlsplit(link)
        if dest.netloc == domain:
            name = unquote(dest.path.lstrip("/"))
            if not name or name.endswith("/"):
                name += "index.html"
            if not (public / name).is_file():
                errors.append("Missing website path: " + link)
            elif dest.fragment and name in pages and dest.fragment not in pages[name].ids:
                errors.append("Missing anchor: " + link)
        elif not dest.scheme and not dest.netloc and dest.path:
            if not (f.parent / unquote(dest.path)).exists():
                errors.append("Broken project link in " + str(f) + ": " + link)
if errors:
    sys.exit("\n".join(errors))
print("OK", domain, len(pages), "HTML pages and project links")
