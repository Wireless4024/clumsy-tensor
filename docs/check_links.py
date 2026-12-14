#!/usr/bin/env python3
"""Check the rendered mdBook's local links and fragments; no network access."""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "a" and values.get("name"):
            self.ids.add(values["name"])
        for key in ("href", "src"):
            if values.get(key):
                self.links.append(values[key])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, default=Path(__file__).resolve().parents[1] / "target/book")
    args = parser.parse_args()
    root = args.book.resolve()
    if not (root / "index.html").is_file():
        parser.error(f"{root} is not a built book; run 'mdbook build docs' first")
    pages: dict[Path, Page] = {}
    for path in sorted(root.rglob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        pages[path] = page
    errors: set[str] = set()
    checked = 0
    for source, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            if url.path.startswith("/"):
                target = (root / unquote(url.path).lstrip("/")).resolve()
            else:
                target = (source.parent / unquote(url.path)).resolve() if url.path else source
            if target.is_dir():
                target /= "index.html"
            checked += 1
            where = source.relative_to(root)
            if not target.is_relative_to(root):
                errors.add(f"{where}: link escapes the book: {link}")
            elif not target.is_file():
                errors.add(f"{where}: missing local target: {link}")
            elif url.fragment and target.suffix == ".html" and unquote(url.fragment) not in pages[target].ids:
                errors.add(f"{where}: missing fragment: {link}")
    for error in sorted(errors):
        print(error)
    print(f"Checked {checked} local links across {len(pages)} HTML pages; {len(errors)} errors.")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
