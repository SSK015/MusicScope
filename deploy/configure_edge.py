"""Configure the Nginx MusicScope snippet and HTTP Basic Auth; credentials never appear in stdout."""
from __future__ import annotations

import argparse
import crypt
import datetime
import grp
import json
import os
import pwd
import secrets
import stat
import subprocess
import tempfile
import urllib.request
from pathlib import Path


def write_atomic(path: Path, data: str | bytes, mode: int = 0o644, uid: int = 0, gid: int = 0) -> None:
    if isinstance(data, str):
        data = data.encode("utf-8")
    fd, name = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        temporary.chmod(mode)
        os.chown(temporary, uid, gid)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Configure Nginx HTTP Basic Auth and reverse-proxy snippet for the MusicScope viewer."
    )
    parser.add_argument("--host", required=True, help="Public hostname, e.g. musicscope.example.com")
    parser.add_argument(
        "--owner",
        default=os.environ.get("SUDO_USER", "ubuntu"),
        help="Local Linux user who owns ~/.config/musicscope/access.json (default: SUDO_USER or ubuntu)",
    )
    parser.add_argument("--username", default="music", help="HTTP Basic Auth username (default: music)")
    parser.add_argument(
        "--site-config",
        type=Path,
        default=None,
        help="Optional existing Nginx site file to patch with the MusicScope snippet include.",
    )
    parser.add_argument(
        "--anchor-line",
        default=None,
        help="Unique line inside --site-config after which to insert the snippet include.",
    )
    args = parser.parse_args()

    if os.geteuid() != 0:
        raise SystemExit("Run using sudo.")
    with urllib.request.urlopen("http://127.0.0.1:8766/api/health", timeout=10) as response:
        assert json.load(response)["mode"] == "viewer"

    user = pwd.getpwnam(args.owner)
    private = Path(user.pw_dir) / ".config" / "musicscope"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    private.chmod(0o700)
    os.chown(private, user.pw_uid, user.pw_gid)
    access = private / "access.json"
    if access.exists():
        credentials = json.loads(access.read_text(encoding="utf-8"))
        assert credentials["username"] == args.username
    else:
        alphabet = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        password = "-".join("".join(secrets.choice(alphabet) for _ in range(6)) for _ in range(4))
        credentials = {
            "username": args.username,
            "password": password,
            "url": f"https://{args.host}/musicscope/",
        }
        write_atomic(access, json.dumps(credentials), 0o600, user.pw_uid, user.pw_gid)
    access.chmod(0o600)
    os.chown(access, user.pw_uid, user.pw_gid)

    auth = Path("/etc/nginx/musicscope.htpasswd")
    snippet = Path("/etc/nginx/snippets/musicscope.conf")
    rate = Path("/etc/nginx/conf.d/musicscope-rate.conf")
    targets = [auth, snippet, rate]
    site = args.site_config.resolve(strict=True) if args.site_config else None
    if site is not None:
        targets.append(site)

    originals: dict[Path, tuple[bytes, int, int, int] | None] = {}
    for path in targets:
        if path.exists():
            info = path.stat()
            originals[path] = (path.read_bytes(), stat.S_IMODE(info.st_mode), info.st_uid, info.st_gid)
        else:
            originals[path] = None

    backup = Path("/etc/nginx/backups")
    changed: str | None = None
    if site is not None:
        original = originals[site][0].decode("utf-8")
        changed = original
        include = "    include /etc/nginx/snippets/musicscope.conf;\n"
        if include not in changed:
            if not args.anchor_line:
                raise SystemExit("--anchor-line is required when patching an existing --site-config.")
            marker = args.anchor_line if args.anchor_line.endswith("\n") else args.anchor_line + "\n"
            assert changed.count(marker) == 1, "Anchor line must appear exactly once in --site-config."
            changed = changed.replace(marker, marker + include)
        backup.mkdir(mode=0o700, exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        write_atomic(backup / f"{site.name}-before-musicscope-{stamp}", original, 0o600)

    hashed = crypt.crypt(credentials["password"], crypt.mksalt(crypt.METHOD_SHA512, rounds=100000))
    try:
        write_atomic(auth, f"{args.username}:{hashed}\n", 0o640, 0, grp.getgrnam("www-data").gr_gid)
        write_atomic(rate, "limit_req_zone $binary_remote_addr zone=musicscope_login:1m rate=5r/s;\n")
        write_atomic(
            snippet,
            """location = /musicscope {
    return 308 /musicscope/;
}
location ^~ /musicscope/ {
    auth_basic "MusicScope";
    auth_basic_user_file /etc/nginx/musicscope.htpasswd;
    limit_req zone=musicscope_login burst=30 nodelay;
    limit_req_status 429;
    client_max_body_size 256k;
    proxy_pass http://127.0.0.1:8766/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Authorization "";
    proxy_buffering off;
    proxy_read_timeout 60s;
    proxy_send_timeout 60s;
    add_header Cache-Control "private, no-store" always;
    add_header X-Content-Type-Options nosniff always;
    add_header X-Frame-Options DENY always;
    add_header Referrer-Policy no-referrer always;
    add_header X-Robots-Tag "noindex, nofollow" always;
}
""",
        )
        if site is not None and changed is not None:
            write_atomic(site, changed, *originals[site][1:])
        subprocess.run(["nginx", "-t"], check=True)
        subprocess.run(["systemctl", "reload", "nginx"], check=True)
    except BaseException:
        for path, snapshot in originals.items():
            if snapshot is None:
                path.unlink(missing_ok=True)
            else:
                write_atomic(path, *snapshot)
        subprocess.run(["nginx", "-t"], check=True)
        subprocess.run(["systemctl", "reload", "nginx"], check=True)
        raise

    print(
        json.dumps(
            {
                "configured": True,
                "url": credentials["url"],
                "username": args.username,
                "credential_file": str(access),
                "backup": str(backup) if site is not None else None,
            }
        )
    )


if __name__ == "__main__":
    main()
