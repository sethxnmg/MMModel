"""Optional Docker-backed runner for explicitly supplied, non-networked task code.

This is defense-in-depth, not a substitute for a hardened host or a dedicated
sandbox service. Never expose a privileged Docker socket to untrusted users.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class SandboxError(RuntimeError):
    pass


def run_in_docker(
    command: list[str],
    *,
    workspace: str | Path,
    image: str,
    timeout_seconds: int = 30,
    memory: str = "512m",
    cpus: str = "1",
) -> subprocess.CompletedProcess[str]:
    """Run argv in a pinned, trusted image without network or writable host mounts.

    The caller must choose a verified image digest (rather than a mutable tag),
    validate inputs, and run Docker on a disposable, unprivileged worker.
    """
    if not command or timeout_seconds <= 0:
        raise ValueError("command must be non-empty and timeout must be positive")
    root = Path(workspace).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("workspace must be a directory")
    if "@sha256:" not in image:
        raise ValueError("Use a trusted image pinned by sha256 digest")

    argv = [
        "docker", "run", "--rm", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--pids-limit=64", f"--memory={memory}", f"--cpus={cpus}",
        "--user=65534:65534", "--env=PATH=/usr/local/bin:/usr/bin:/bin",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--mount", f"type=bind,src={root},dst=/workspace,readonly",
        "--workdir=/workspace", image, *command,
    ]
    try:
        return subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env={"PATH": "/usr/bin:/bin"},
        )
    except FileNotFoundError as exc:
        raise SandboxError("Docker CLI is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise SandboxError(f"Sandbox exceeded {timeout_seconds}s timeout") from exc
