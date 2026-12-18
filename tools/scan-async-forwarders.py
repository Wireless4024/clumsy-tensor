#!/usr/bin/env python3
"""Warn about Rust async functions and closures that only forward an await."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def children(node, kind):
    return [c for c in node.get("children", ()) if c["kind"] == kind]


def nodes(node):
    return [c for c in node.get("children", ()) if c["type"] == "Node"]


def has_inner_await(expr):
    pending = nodes(expr)
    while pending:
        node = pending.pop()
        if node["kind"] == "AWAIT_EXPR":
            return True
        # Nested functions, closures and async blocks own their suspension points.
        if node["kind"] in ("FN", "CLOSURE_EXPR") or children(node, "ASYNC_KW"):
            continue
        pending.extend(nodes(node))
    return False


def forwards_await(item):
    if not children(item, "ASYNC_KW"):
        return False
    # The body is the final node of a definition. Closures can omit the braces.
    expr = nodes(item)[-1]
    if expr["kind"] == "BLOCK_EXPR":
        if children(expr, "ASYNC_KW"):
            return False  # `async |x| async { ... }` returns another future.
        body, = children(expr, "STMT_LIST")
        statements = nodes(body)
        if len(statements) != 1:
            return False
        expr = statements[0]
    if expr["kind"] == "EXPR_STMT":
        # `return child.await;` forwards the value; `child.await;` discards it.
        returns = children(expr, "RETURN_EXPR")
        if not returns:
            return False
        expr = returns[0]
    if expr["kind"] == "RETURN_EXPR":
        values = nodes(expr)
        if not values:  # `return;`
            return False
        expr = values[-1]
    return expr["kind"] == "AWAIT_EXPR" and not has_inner_await(expr)


def scan(path):
    source = path.read_bytes()
    if b"async" not in source:
        return
    tree = json.loads(subprocess.check_output(["rust-analyzer", "parse", "--json"], input=source))
    pending = [tree]
    while pending:
        n = pending.pop()
        if n["kind"] == "ERROR":
            raise ValueError(f"{path}:{n['start'][1] + 1}: Rust syntax error")
        if n["kind"] == "FN" and forwards_await(n):
            name, = children(n, "NAME")
            text = source[name["start"][0]:name["end"][0]].decode()
            yield name["start"][1] + 1, f"`{text}`"
        elif n["kind"] == "CLOSURE_EXPR" and forwards_await(n):
            keyword, = children(n, "ASYNC_KW")
            yield keyword["start"][1] + 1, "async closure"
        pending.extend(reversed(nodes(n)))


def rust_files(paths):
    if not paths:
        # Include staged and unstaged edits, but not build artifacts or the entire workspace.
        names = subprocess.check_output(
            ["git", "diff", "HEAD", "--name-only", "--diff-filter=ACMR", "-z", "--", "*.rs"]
        )
        new = subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard", "-z", "--", "*.rs"])
        return sorted({Path(os.fsdecode(p)) for p in (names + new).split(b"\0") if p})
    files = set()
    for path in paths:
        if path.is_dir():
            files.update(path.rglob("*.rs"))
        elif path.is_file() and path.suffix == ".rs":
            files.add(path)
        else:
            raise ValueError(f"not a Rust file or source directory: {path}")
    return sorted(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="*", type=Path, help="Rust files or source directories; default: changed Rust files")
    args = p.parse_args()
    for path in rust_files(args.paths):
        for line, label in scan(path):
            print(f"{path}:{line}: warning[tail-await]: {label} only forwards an await; "
                  "check borrows and construction timing before returning the future directly", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"scan-async-forwarders: {error}")
