"""Kernel-released leases for Linux coordinator state machines."""

import os
import stat


def acquire(path):
    import fcntl

    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    stream = os.fdopen(fd, "r+b")
    try:
        info = os.fstat(fd)
        if (
            info.st_uid != os.getuid()
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_mode & 0o022
        ):
            raise RuntimeError("Untrusted coordinator lease")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Workflow is already advancing") from None
        return stream
    except BaseException:
        stream.close()
        raise


def exclusive(stream, tries=10):
    """LOCK_EX|LOCK_NB, retried briefly: a status probe that tests the same
    lock for a moment must not make a real start fail as "already running"."""
    import fcntl
    import time

    for attempt in range(tries):
        try:
            return fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if attempt == tries - 1:
                raise
            time.sleep(0.02)
