"""Check hosted segmented playback without mutating annotations or exposing credentials."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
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
    parser = argparse.ArgumentParser(description="Verify segmented playback on a hosted MusicScope viewer.")
    parser.add_argument("--base-url", default=os.environ.get("MUSICSCOPE_BASE_URL"), required=False,
                        help="Hosted viewer base URL, e.g. https://musicscope.example.com/musicscope")
    parser.add_argument("--job-id", default=os.environ.get("MUSICSCOPE_JOB_ID"), required=False,
                        help="Imported 32-char hex job ID with playback.json.")
    parser.add_argument("--credentials-file", default=None, help="Path to local access.json with username and password.")
    parser.add_argument("--ssh-target", default=os.environ.get("MUSICSCOPE_SSH_TARGET"),
                        help="Optional SSH target (user@host) to read remote credentials over SSH.")
    parser.add_argument("--remote-credentials-path", default="~/.config/musicscope/access.json",
                        help="Remote credentials file path when using --ssh-target.")
    args = parser.parse_args()

    if not args.base_url or not args.job_id:
        raise SystemExit("--base-url and --job-id (or MUSICSCOPE_BASE_URL / MUSICSCOPE_JOB_ID) are required.")

    base = args.base_url.rstrip("/")
    prefix = urlsplit(base).path.rstrip("/") or "/musicscope"
    job = args.job_id
    credentials = _load_credentials(args)
    token = base64.b64encode((credentials["username"] + ":" + credentials["password"]).encode()).decode()

    def request(path: str, auth: bool = True, headers=None):
        header = {"Authorization": "Basic " + token} if auth else {}
        header.update(headers or {})
        before = time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, headers=header), timeout=45) as response:
                data = response.read()
                return response.status, dict(response.headers), data, time.perf_counter() - before
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read(), time.perf_counter() - before

    status, _, raw, _ = request("/api/jobs/" + job + "/result")
    assert status == 200, status
    result = json.loads(raw)
    playback = result["playback"]
    report = {
        "revision": result["revision"],
        "events": len(result["events"]),
        "generation": playback["generation"],
        "tracks": {},
        "checks": [],
    }
    assert playback["version"] == 1
    stems = [track["instrument"] for track in result["tracks"] if track["available"]]
    for stem, track in playback["tracks"].items():
        segments = track["segments"]
        cursor = 0.0
        for index, part in enumerate(segments):
            assert part["index"] == index and abs(part["start"] - cursor) < 1e-6
            assert part["offset"] >= 0 and part["offset"] + part["duration"] <= part["buffer_duration"] + 1e-6
            cursor = part["start"] + part["duration"]
        assert abs(cursor - result["duration"]) < 1e-6
        report["tracks"][stem] = {"segments": len(segments), "bytes": sum(s["bytes"] for s in segments)}
    paths = [playback["tracks"][stem]["segments"][0]["url"] for stem in stems]
    paths = [p[len(prefix):] if p.startswith(prefix + "/") else p for p in paths]
    status, _, _, _ = request(paths[0], auth=False)
    assert status == 401, status
    report["checks"].append("unauthenticated segment rejected")
    before = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as executor:
        responses = list(executor.map(request, paths))
    report["first_group_download_seconds"] = round(time.perf_counter() - before, 3)
    report["first_group_bytes"] = sum(len(r[2]) for r in responses)
    for stem, response in zip(stems, responses):
        assert response[0] == 200
        assert len(response[2]) == playback["tracks"][stem]["segments"][0]["bytes"]
    report["checks"].append("parallel first segments downloaded")
    for stem, track in playback["tracks"].items():
        path = track["segments"][-1]["url"]
        if path.startswith(prefix + "/"):
            path = path[len(prefix):]
        status, header, body, _ = request(path, headers={"Range": "bytes=0-127"})
        assert status == 206 and len(body) == 128
        assert any(k.lower() == "content-range" and v.startswith("bytes 0-127/") for k, v in header.items())
        time.sleep(0.25)
    report["checks"].append("last segments byte ranges")
    status, _, raw, _ = request("/")
    assert status == 200
    assets = re.findall(r'(?:src|href)="([^"]+)"', raw.decode())
    for path in assets:
        assert path.startswith(prefix + "/assets/")
        status, _, _, _ = request(path[len(prefix):], auth=False)
        assert status == 401
    report["checks"].append("assets protected")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
