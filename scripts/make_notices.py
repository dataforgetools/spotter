"""Write licenses/LIBRARIES.txt: the Rust and JavaScript libraries built into Spotter.

    python scripts/make_notices.py        (after `pnpm install` in app/)
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
NAMES = ("license", "licence", "copying", "notice", "copyright", "unlicense")

MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""


def licence_files(folder):
    found = []
    for path in sorted(folder.rglob("*")):
        inside = path.relative_to(folder).parts
        if len(inside) <= 2 and path.is_file() and path.name.lower().startswith(NAMES) and path.suffix not in (".rs", ".js"):
            found.append(path)
    return found


def rust():
    """Crates linked into the programs; build and test helpers are left out."""
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--filter-platform", "x86_64-pc-windows-msvc"],
        cwd=APP / "src-tauri"))
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    seen, todo = set(), [meta["resolve"]["root"]]
    while todo:
        current = todo.pop()
        for dep in nodes[current]["deps"]:
            if dep["pkg"] not in seen and any(k["kind"] is None for k in dep["dep_kinds"]):
                seen.add(dep["pkg"])
                todo.append(dep["pkg"])
    for package in (packages[i] for i in seen):
        yield (package["name"], package["version"], package["license"] or "see files",
               ", ".join(package["authors"]), package["repository"] or "", Path(package["manifest_path"]).parent)


def javascript():
    todo = list(json.loads((APP / "package.json").read_text(encoding="utf-8")).get("dependencies", {}))
    seen = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        folder = (APP / "node_modules" / name).resolve()
        data = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        todo += data.get("dependencies", {})
        author = data.get("author", "")
        yield (name, data["version"], data.get("license", "see files"),
               author.get("name", "") if isinstance(author, dict) else author, "", folder)


libraries = sorted(set(rust()) | set(javascript()), key=lambda x: (x[0].lower(), x[1]))
texts, rows, bare = {}, [], []
for name, version, licence, authors, repository, folder in libraries:
    rows.append(f"{name} {version} | {licence} | {authors} | {repository or 'https://www.npmjs.com/package/' + name}")
    files = licence_files(folder)
    if not files:
        bare.append(f"{name} {version}")
    for file in files:
        text = file.read_text(encoding="utf-8", errors="replace").strip().replace("\r\n", "\n")
        texts.setdefault(text, []).append(f"{name} {version}")

out = ["Libraries built into Spotter: name and version | licence | authors | source", "", *rows, ""]
out += ["These publish no licence file; the licence named above applies, with the authors as copyright",
        "holders. The Apache-2.0 text is in RT-DETR-Apache-2.0.txt, and the MIT text is:", "",
        ", ".join(bare), "", MIT, ""]
for text, users in texts.items():
    out += ["-" * 80, "Used by: " + ", ".join(users), "", text, ""]
(ROOT / "licenses" / "LIBRARIES.txt").write_text("\n".join(out), encoding="utf-8", newline="\n")
print(f"{len(libraries)} libraries, {len(texts)} distinct licence texts, {len(bare)} without a file")
