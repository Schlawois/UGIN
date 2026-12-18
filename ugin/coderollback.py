"""Owner-only rollback of a previously authorized code update; no generic paths."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from .common import Denied, atomic_write, canonical, read_json
from .release import UPDATABLE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trusted(path, production):
    for item in (path, *path.parents):
        if item.is_symlink():
            raise Denied("Symlink in administrative rollback state")
        if production:
            value = item.stat()
            if value.st_uid != 0 or value.st_mode & 0o022:
                raise Denied("Rollback requires root-controlled administrative files")


def rollback(
    request,
    *,
    config,
    installation,
    admin_state,
    require_root=True,
    service_stopper=None,
):
    if require_root and os.geteuid() != 0:
        raise Denied("Code rollback requires the administrator identity")
    if not isinstance(request, str) or not re.fullmatch(r"[0-9a-f]{32}", request):
        raise Denied("Invalid rollback request identifier")
    config, installation, admin_state = map(
        lambda p: Path(p).absolute(), (config, installation, admin_state)
    )
    backup_path, result_path = (
        admin_state / (request + ".backup.json"),
        admin_state / (request + ".result.json"),
    )
    for path in (backup_path, result_path, config / "integrity.json"):
        trusted(path, require_root)
        if path.stat().st_size > 1024 * 1024:
            raise Denied("Administrative state is too large")
    backup, result = read_json(backup_path), read_json(result_path)
    if (
        backup.get("action") not in ("code.update", "code.install")
        or result.get("action") != backup["action"]
        or result.get("status") != "applied"
    ):
        raise Denied("Only a completed authorized code change can be rolled back")
    target = Path(backup["path"])
    try:
        parts = target.relative_to(installation).parts
    except ValueError:
        raise Denied("Rollback target is outside the installation") from None
    allowed = len(parts) == 2 and (
        (
            parts[0] == "ugin"
            and parts[1].endswith(".py")
            and parts[1][:-3] in UPDATABLE
            and backup["action"] == "code.update"
        )
        or (
            parts[0] == "extensions"
            and re.fullmatch(r"[a-z][a-z0-9_]{0,40}\.py", parts[1])
            and backup["action"] == "code.install"
        )
    )
    if not allowed:
        raise Denied("Protected files are not code rollback targets")
    trusted(target, require_root)
    if not target.is_file() or sha(target) != result["sha256"]:
        raise Denied("Installed code changed after the authorized update")
    old = bytes.fromhex(backup["old_hex"]) if backup["old_hex"] is not None else None
    if old is not None and (
        len(old) > 48000
        or hashlib.sha256(old).hexdigest()
        != backup["integrity"]["files"].get(str(target))
    ):
        raise Denied("Rollback bytes do not match the original integrity manifest")
    if backup["action"] == "code.update" and old is None:
        raise Denied("Original module is missing from the backup")
    manifest = read_json(config / "integrity.json")
    if manifest["files"].get(str(target)) != result["sha256"]:
        raise Denied("Installed code is not bound by the current integrity manifest")
    for name, expected in manifest["files"].items():
        path = Path(name)
        trusted(path, require_root)
        if path != target and sha(path) != expected:
            raise Denied(
                "Another protected installation file changed; inspect before rollback"
            )
    journal = config / "admin-results.json"
    entries = read_json(journal)
    if entries.get("schema") != 1 or not isinstance(entries.get("results"), list):
        raise Denied("Administrative result journal damaged")
    # The exclusive marker prevents duplicate or concurrent rollback attempts.
    marker = admin_state / (request + ".rollback-consumed")
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise Denied(
            "Rollback already consumed; inspect its recorded outcome"
        ) from None
    os.close(fd)
    if service_stopper:
        service_stopper()
    elif require_root:
        subprocess.run(
            [
                "/usr/bin/systemctl",
                "stop",
                "ugin-brain.service",
                "ugin-usd.service",
                "ugin-suu.service",
            ],
            check=True,
            timeout=30,
        )
    if old is None:
        target.unlink()
    else:
        atomic_write(target, old, 0o644)
    entries["results"] = (
        entries["results"]
        + [
            {
                "request": request,
                "action": backup["action"],
                "status": "rolled_back",
                "at": time.time(),
            }
        ]
    )[-128:]
    atomic_write(journal, canonical(entries), 0o644)
    from .security import build_manifest

    files = [Path(name) for name in manifest["files"] if Path(name).exists()]
    build_manifest(config, files)
    restored = {
        "status": "rolled_back",
        "request": request,
        "services": "stopped",
        "at": time.time(),
    }
    atomic_write(admin_state / (request + ".rollback-result.json"), canonical(restored))
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--config", default="/etc/ugin")
    parser.add_argument("--installation", required=True)
    parser.add_argument("--admin-state", default="/var/lib/ugin-admin")
    args = vars(parser.parse_args())
    print(json.dumps(rollback(**args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
