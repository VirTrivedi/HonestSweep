"""Detect a network filesystem, where SQLite's WAL mode is not safe.

WAL needs shared memory between the processes that use the database, which a network mount
(NFS, SMB/CIFS, sshfs ...) cannot give. Detection is best effort: Linux reads ``/proc/mounts``,
macOS reads the output of ``mount``, Windows asks for the drive type. Anything else, or any
failure to find out, says "local".
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

NETWORK_TYPES = {"nfs", "nfs3", "nfs4", "cifs", "smb", "smb2", "smb3", "smbfs", "afpfs", "afp", "9p",
                 "ceph", "glusterfs", "lustre", "beegfs", "gpfs", "webdav", "davfs", "sshfs",
                 "fuse.sshfs", "fuse.glusterfs", "fuse.cephfs", "fuse.rclone", "fuse.s3fs",
                 "fuse.gcsfuse", "fuse.davfs", "ncpfs", "vboxsf", "virtiofs", "prl_fs", "vmhgfs",
                 "vmhgfs-fuse", "fuse.vmhgfs-fuse", "fuse.gvfsd-fuse", "afs"}


def _unescape(field: str) -> str:
    """/proc/mounts writes space, tab, newline and backslash as octal escapes (\\040 ...)."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def parse_proc_mounts(text: str) -> list[tuple[str, str]]:
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.append((_unescape(parts[1]), parts[2]))
    return out


def _mount_table_linux() -> list[tuple[str, str]]:
    return parse_proc_mounts(Path("/proc/mounts").read_text(encoding="utf-8", errors="replace"))


def _mount_executable() -> str | None:
    """The ``mount`` program: on PATH if there, else the standard system locations.

    A bare ``mount`` fails with FileNotFoundError when PATH lacks /sbin (cron, some IDE
    terminals, minimal containers), which would read as "local" and hide a network filesystem.
    """
    found = shutil.which("mount")
    if found:
        return found
    for candidate in ("/sbin/mount", "/usr/sbin/mount"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _mount_table_darwin() -> list[tuple[str, str]]:
    exe = _mount_executable()
    if exe is None:
        return []
    text = subprocess.run([exe], capture_output=True, text=True, timeout=5, check=False).stdout
    out = []
    for line in text.splitlines():  # "//u@host/share on /Volumes/x (smbfs, nodev, ...)"
        if " on " in line and line.rstrip().endswith(")") and "(" in line:
            _, _, rest = line.partition(" on ")
            mountpoint, _, opts = rest.rpartition(" (")
            out.append((mountpoint, opts.split(",")[0].strip()))
    return out


def fs_type(table: list[tuple[str, str]], path: Path) -> str | None:
    """The filesystem type of the longest mount point that contains ``path``."""
    best, found = -1, None
    p = path.as_posix()
    for mountpoint, kind in table:
        mp = mountpoint.rstrip("/") or "/"
        if (p == mp or p.startswith(mp.rstrip("/") + "/")) and len(mp) > best:
            best, found = len(mp), kind
    return found


@lru_cache(maxsize=1)
def _table() -> tuple[tuple[str, str], ...]:
    try:
        if sys.platform.startswith("linux"):
            return tuple(_mount_table_linux())
        if sys.platform == "darwin":
            return tuple(_mount_table_darwin())
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return ()


def _windows_remote(path: Path) -> str | None:
    import ctypes
    s = str(path)
    if s.startswith("\\\\?\\UNC\\") or (s.startswith("\\\\") and not s.startswith("\\\\?\\")):
        return "unc"
    drive = os.path.splitdrive(s)[0]
    if drive:
        windll = getattr(ctypes, "windll", None)
        if windll is not None and windll.kernel32.GetDriveTypeW(drive + "\\") == 4:  # DRIVE_REMOTE
            return "remote-drive"
    return None


def network_fs(path: Path) -> str | None:
    """The network filesystem type ``path`` lives on ("nfs4", "smbfs" ...), or None if local or unknown."""
    try:
        path = Path(path).resolve()
        if os.name == "nt":
            return _windows_remote(path)
        kind = fs_type(list(_table()), path)
    except (OSError, ValueError):
        return None
    return kind if kind is not None and kind.lower() in NETWORK_TYPES else None
