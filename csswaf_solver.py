#!/usr/bin/env python3
"""
CSSWAF POC solver
=================

csswaf (https://github.com/yzqzss/csswaf) is a "NoJS" anti-bot reverse proxy.
A browser that hits it receives a 403 page containing a CSS animation:

    @keyframes csswaf-load {
      66% { content: url('/_csswaf/img/C?sid=<sid>'); }
      0%  { content: url('/_csswaf/img/A?sid=<sid>'); }
      ...
    }

The keyframe lines are emitted in shuffled text order, but each `content: url()`
is bound to the percentage at which the browser loads it. The WAF records the
arrival order of those `/_csswaf/img/<ID>` requests and compares it with the
expected sequence. Get the order right and the session behind the
`csswaf_session` cookie is marked valid and the proxy starts forwarding.

How this solver works:
  1. Request the page with a `Mozilla` User-Agent (a non-Mozilla UA is simply
     proxied, which is a different, trivial bypass and not what is modelled).
  2. Parse the `@keyframes csswaf-load` block, sort the URLs by percentage.
  3. GET exactly those image URLs, sequentially, in ascending percentage order
     so the arrivals match the expected sequence.
  4. Re-request the page: the cookie is now valid and the real content comes
     back.

Honeypots are avoided on purpose: only `content: url(...)` entries inside the
`csswaf-load` keyframes are requested. The `&from=img_src|a_href|css_content_url`
images, hidden links and lazy `<img>` decoys are never touched, because loading
any of them marks the session as a bot.

Usage:
    python csswaf_solver.py https://csswaf-demo.othing.xyz
    python csswaf_solver.py http://127.0.0.1:8081 --expect "Hello, world!"

Requires: requests (pip install requests)
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urljoin, urlparse

import requests

DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
)
CHALLENGE_MARKER = "csswaf-load"

KEYFRAMES_RE = re.compile(r"@keyframes\s+csswaf-load\s*\{")
STEP_RE = re.compile(
    r"(?P<pct>\d+(?:\.\d+)?)%\s*\{\s*content\s*:\s*url\(\s*['\"]?(?P<url>[^'\")]+)"
)
SESSION_RE = re.compile(r"Session ID:\s*([A-Za-z0-9_\-=+/]+)")


def log(msg: str) -> None:
    print(f"[*] {msg}", file=sys.stderr, flush=True)


def fail(msg: str) -> None:
    print(f"[!] {msg}", file=sys.stderr, flush=True)


class SolveError(RuntimeError):
    pass


@dataclass(frozen=True)
class Step:
    """One `NN% { content: url(...) }` entry of the loading animation."""

    percent: float
    url: str
    image_id: str


@dataclass
class Challenge:
    session_id: str
    steps: list[Step]
    honeypots: int
    raw: str = field(repr=False, default="")


def _extract_braced(text: str, open_index: int) -> str:
    """Return the contents of the brace block that starts at `open_index`."""
    depth = 0
    for i in range(open_index, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : i]
    raise SolveError("unbalanced braces in challenge page")


def parse_challenge(html: str, base_url: str) -> Challenge:
    """Extract the session id and the ordered image steps from the page."""
    m = KEYFRAMES_RE.search(html)
    if not m:
        raise SolveError("no @keyframes csswaf-load block found")
    block = _extract_braced(html, m.end() - 1)

    steps: list[Step] = []
    for match in STEP_RE.finditer(block):
        url = urljoin(base_url, match.group("url").strip())
        # Honeypot entries live outside the keyframes, but be defensive: any
        # URL carrying a "from=" marker is a decoy, never a real animation key.
        if "from" in parse_qs(urlparse(url).query):
            continue
        image_id = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
        if not image_id:
            continue
        steps.append(Step(float(match.group("pct")), url, image_id))

    if not steps:
        raise SolveError("csswaf-load block has no image steps")

    session_id = SESSION_RE.search(html)
    sid = session_id.group(1) if session_id else ""
    if not sid:
        for step in steps:
            sid = (parse_qs(urlparse(step.url).query).get("sid") or [""])[0]
            if sid:
                break
    if not sid:
        raise SolveError("could not determine the session id")

    seen: dict[float, str] = {}
    for step in steps:
        if step.percent in seen:
            raise SolveError(
                f"ambiguous order: {seen[step.percent]} and {step.image_id} "
                f"both load at {step.percent:g}%"
            )
        seen[step.percent] = step.image_id

    honeypots = len(re.findall(r"/_csswaf/img/[^'\"\s>]+from=", html))
    return Challenge(sid, steps, honeypots, html)


class Solver:
    def __init__(
        self,
        url: str,
        user_agent: str = DEFAULT_UA,
        timeout: float = 15.0,
        delay: float = 0.0,
        verify_tls: bool = True,
        reverse: bool = False,
        expect: str | None = None,
        check_status: bool = False,
    ) -> None:
        self.url = url
        self.ua = user_agent
        self.timeout = timeout
        self.delay = delay
        self.reverse = reverse
        self.expect = expect
        self.check_status = check_status
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.ua})
        self.session.verify = verify_tls

    # -- HTTP helpers -------------------------------------------------------
    def _page(self) -> requests.Response:
        headers = {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        }
        return self.session.get(self.url, headers=headers, timeout=self.timeout)

    def _image(self, step: Step) -> requests.Response:
        headers = {
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            "Cache-Control": "no-cache",
            "Referer": self.url,
        }
        return self.session.get(step.url, headers=headers, timeout=self.timeout)

    def _sessionstatus_ok(self) -> bool | None:
        """Ask the WAF's own status image endpoint whether we are validated."""
        parts = urlparse(self.url)
        status_url = f"{parts.scheme}://{parts.netloc}/_csswaf/res/sessionstatus.webp"
        r = self.session.get(
            status_url,
            headers={"Accept": "image/webp,image/*,*/*;q=0.8", "Cache-Control": "no-cache"},
            timeout=self.timeout,
            allow_redirects=False,
        )
        location = r.headers.get("Location", "")
        if "happy" in location:
            return True
        if "sad" in location:
            return False
        return None

    # -- flow ---------------------------------------------------------------
    def solve(self) -> bool:
        r = self._page()
        if CHALLENGE_MARKER not in r.text:
            log(f"no challenge served (HTTP {r.status_code}); nothing to solve")
            return self._check_final(r)

        challenge = parse_challenge(r.text, str(r.url))
        log(f"session id: {challenge.session_id}")
        log(f"honeypot decoys detected in page: {challenge.honeypots} (ignored)")

        steps = sorted(challenge.steps, key=lambda s: s.percent)
        if self.reverse:
            steps = list(reversed(steps))
        log("expected load order: " + " -> ".join(
            f"{s.image_id}({s.percent:g}%)" for s in steps
        ))

        for i, step in enumerate(steps, 1):
            resp = self._image(step)
            ctype = resp.headers.get("Content-Type", "")
            if resp.status_code != 200 or "image" not in ctype:
                raise SolveError(
                    f"step {i}: {step.image_id} returned HTTP {resp.status_code} "
                    f"({ctype or 'no content-type'})"
                )
            log(f"  loaded {i}/{len(steps)}: {step.image_id} "
                f"({step.percent:g}%, {len(resp.content)} bytes)")
            if self.delay:
                time.sleep(self.delay)

        if self.check_status:
            status = self._sessionstatus_ok()
            log(f"WAF session status: {status!r}")

        return self._verify()

    def _verify(self) -> bool:
        r = self._page()
        if CHALLENGE_MARKER in r.text:
            fail(f"still challenged (HTTP {r.status_code}) - order was rejected")
            return False
        if r.status_code != 200:
            fail(f"page returned HTTP {r.status_code}")
            return False
        if self.expect and self.expect not in r.text:
            fail(f"page does not contain expected text {self.expect!r}")
            return False
        log(f"session accepted, proxied response: HTTP {r.status_code}, "
            f"{len(r.content)} bytes")
        return True

    def _check_final(self, r: requests.Response) -> bool:
        if r.status_code != 200:
            fail(f"page returned HTTP {r.status_code}")
            return False
        if self.expect and self.expect not in r.text:
            fail(f"page does not contain expected text {self.expect!r}")
            return False
        return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Solve the csswaf (CSS-based anti-bot WAF) challenge.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("url", help="URL protected by csswaf")
    p.add_argument("--ua", default=DEFAULT_UA, help="User-Agent (must contain 'Mozilla')")
    p.add_argument("--timeout", type=float, default=15.0, help="request timeout, seconds")
    p.add_argument("--delay", type=float, default=0.0,
                   help="pause between image loads, seconds")
    p.add_argument("--expect", default=None,
                   help="substring that must appear in the final proxied page")
    p.add_argument("--insecure", action="store_true", help="skip TLS verification")
    p.add_argument("--check-status", action="store_true",
                   help="query /_csswaf/res/sessionstatus.webp for a verdict")
    p.add_argument("--reverse", action="store_true",
                   help="send the reversed order (demonstrates rejection)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if "Mozilla" not in args.ua:
        fail("User-Agent must contain 'Mozilla', otherwise csswaf just proxies "
             "the request and no challenge is issued")
        return 2

    solver = Solver(
        args.url,
        user_agent=args.ua,
        timeout=args.timeout,
        delay=args.delay,
        verify_tls=not args.insecure,
        reverse=args.reverse,
        expect=args.expect,
        check_status=args.check_status,
    )
    try:
        ok = solver.solve()
    except (SolveError, requests.RequestException) as exc:
        fail(str(exc))
        return 1

    print("SOLVED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
