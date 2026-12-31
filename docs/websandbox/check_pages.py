"""Smoke-test the built Pages artifact on loopback before uploading it."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading

from build import SITE


def check(site):
    # WebSandbox --pages enforces 25 MiB per asset. Stay within the Free plan's
    # file count too: https://developers.cloudflare.com/pages/platform/limits/
    count = sum(path.is_file() for path in site.rglob("*"))
    if count > 20_000:
        raise SystemExit(f"{count} files exceed the Pages limit of 20,000")

    # The kit emits prefix rules only. Serve the actual values, not a second
    # set of isolation headers that could hide a broken publication.
    rules = {}
    for line in (site / "_headers").read_text().splitlines():
        if line.startswith("/") and line.endswith("/*"):
            headers = rules[line[:-1]] = []
        elif line.startswith("  ") and rules:
            name, value = line.strip().split(": ", 1)
            headers.append((name, value))
        else:
            raise SystemExit(f"Unexpected Pages header rule: {line}")
    if "/" not in rules:
        raise SystemExit("Missing global /* rule in _headers")

    class Pages(SimpleHTTPRequestHandler):
        def end_headers(self):
            for prefix, entries in rules.items():
                if self.path.startswith(prefix):
                    for name, value in entries:
                        self.send_header(name, value)
            super().end_headers()

        def log_request(self, code="-", size="-"):
            if code != 200:
                super().log_request(code, size)

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Pages, directory=site)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            subprocess.run(["node", Path(__file__).with_name("check.cjs"), url], check=True)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    check(SITE)
