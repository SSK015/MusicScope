"""External HTTPS verification for a hosted MusicScope viewer; credentials never appear in output."""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit


def _load_credentials(args: argparse.Namespace) -> dict[str, str]:
    if args.credentials_file:
        with open(args.credentials_file, encoding="utf-8") as handle:
            return json.load(handle)
    if args.ssh_target:
        raw = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", args.ssh_target, "cat", args.remote_credentials_path]
        )
        return json.loads(raw)
    username = os.environ.get("MUSICSCOPE_USERNAME")
    password = os.environ.get("MUSICSCOPE_PASSWORD")
    if username and password:
        return {"username": username, "password": password}
    raise SystemExit("Provide --credentials-file, --ssh-target, or MUSICSCOPE_USERNAME/MUSICSCOPE_PASSWORD.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify external HTTPS security and reversible editing on a hosted viewer.")
    parser.add_argument("--base-url", default=os.environ.get("MUSICSCOPE_BASE_URL"), required=False,
                        help="Hosted viewer base URL, e.g. https://musicscope.example.com/musicscope")
    parser.add_argument("--job-id", default=os.environ.get("MUSICSCOPE_JOB_ID"), required=False,
                        help="Imported 32-char hex job ID to verify.")
    parser.add_argument("--expected-events", type=int, default=None,
                        help="Optional expected event count for the imported job.")
    parser.add_argument("--credentials-file", default=None, help="Path to local access.json with username and password.")
    parser.add_argument("--ssh-target", default=os.environ.get("MUSICSCOPE_SSH_TARGET"),
                        help="Optional SSH target (user@host) to read remote credentials over SSH.")
    parser.add_argument("--remote-credentials-path", default="~/.config/musicscope/access.json",
                        help="Remote credentials file path when using --ssh-target.")
    args = parser.parse_args()

    if not args.base_url or not args.job_id:
        raise SystemExit("--base-url and --job-id (or MUSICSCOPE_BASE_URL / MUSICSCOPE_JOB_ID) are required.")

    base = args.base_url.rstrip("/")
    parsed = urlsplit(base)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    prefix = parsed.path.rstrip("/") or "/musicscope"
    job = args.job_id

    credentials = _load_credentials(args)
    token = base64.b64encode((credentials["username"] + ":" + credentials["password"]).encode()).decode()
    wrong = base64.b64encode((credentials["username"] + ":definitely-invalid").encode()).decode()

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **kw):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    checks: list[dict[str, object]] = []

    def request(path: str, auth: bool = False, method: str = "GET", body=None, extra=None):
        headers = {"Authorization": "Basic " + token} if auth else {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if extra:
            headers.update(extra)
        req = urllib.request.Request(
            base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
            method=method,
        )
        try:
            with opener.open(req, timeout=30) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()

    def expect(path: str, expected: int, **kwargs):
        status, headers, body = request(path, **kwargs)
        assert status == expected, (path, status, expected, body[:200])
        checks.append({"path": path, "status": status, "authenticated": kwargs.get("auth", False)})
        time.sleep(0.22)
        return headers, body

    expect("/", 401)
    expect("/api/jobs", 401)
    expect("/api/jobs/" + job + "/audio/drums", 401)
    expect("/api/jobs/" + job + "/export?format=json", 401)
    expect("/source.tar.gz", 401)
    expect("/", 401, extra={"Authorization": "Basic " + wrong})
    _, html = expect("/", 200, auth=True)
    assets = re.findall(r'(?:src|href)="([^"]+)"', html.decode())
    for asset in assets:
        assert asset.startswith(prefix + "/assets/"), asset
        path = asset[len(prefix):]
        expect(path, 401)
        expect(path, 200, auth=True)
    _, raw = expect("/api/health", 200, auth=True)
    health = json.loads(raw)
    assert health["mode"] == "viewer" and health["inference_enabled"] is False
    assert health["capabilities"] == {"separators": [], "drum_backends": []}
    expect("/api/jobs", 200, auth=True)
    _, raw = expect("/api/jobs/" + job + "/result", 200, auth=True)
    result = json.loads(raw)
    assert result["id"] == job
    if args.expected_events is not None:
        assert len(result["events"]) == args.expected_events
    for stem in ["original", "vocals", "drums", "bass", "other"]:
        headers, body = expect("/api/jobs/" + job + "/audio/" + stem, 206, auth=True, extra={"Range": "bytes=0-127"})
        assert len(body) == 128 and headers.get("content-range", "").startswith("bytes 0-127/")
        assert "audio/mpeg" in headers.get("content-type", "")
    for fmt in ["json", "csv"]:
        expect("/api/jobs/" + job + "/export?format=" + fmt, 200, auth=True)
    expect("/source.tar.gz", 200, auth=True)
    expect("/api/jobs", 405, auth=True, method="POST", body={})
    _, raw = expect(
        "/api/jobs/" + job + "/events",
        200,
        auth=True,
        method="POST",
        body={"revision": result["revision"], "timestamp": 0.001, "duration": 0.001, "instrument": "other", "event_type": "unknown"},
        extra={"Origin": origin},
    )
    changed = json.loads(raw)
    added = next(e for e in changed["events"] if e["id"] not in {x["id"] for x in result["events"]})
    path = "/api/jobs/" + job + "/events/" + added["id"]
    expect(path, 403, auth=True, method="PATCH", body={"revision": changed["revision"], "verified": True}, extra={"Origin": "https://untrusted.example"})
    expect(path, 409, auth=True, method="PATCH", body={"revision": result["revision"], "verified": True}, extra={"Origin": origin})
    _, raw = expect(path + "?revision=" + str(changed["revision"]), 200, auth=True, method="DELETE", extra={"Origin": origin})
    final = json.loads(raw)
    assert len(final["events"]) == len(result["events"]) and final["events"] == result["events"]
    print(
        json.dumps(
            {
                "passed": True,
                "checks": checks,
                "revision_after_reversible_edit_check": final["revision"],
                "event_count": len(final["events"]),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
