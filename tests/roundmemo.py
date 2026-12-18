"""Real-round tests: studydata.rows and modeldata.prepare are deterministic and
take seconds per call, so each process computes every distinct result once.

``enable(test)`` (in setUp) patches both module attributes for that test.
Rows come back as deep copies (callers extend them); a prepared dataset is a
byte-identical copy, created like prepare does (new file, mode 0600, linked
into place), keyed by the source's SHA-256 and the context. Anything new,
and every call prepare would refuse, goes to the real function.
"""

import copy
import hashlib
import inspect
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import ugin.modeldata
import ugin.studydata

ORIGINAL_ROWS = ugin.studydata.rows
ORIGINAL_PREPARE = ugin.modeldata.prepare
_ROWS: dict = {}
_PREPARED: dict = {}
_folder = None


def rows(*args, **kwargs):
    bound = inspect.signature(ORIGINAL_ROWS).bind(*args, **kwargs)
    bound.apply_defaults()
    key = repr(sorted(bound.arguments.items()))
    if key not in _ROWS:
        _ROWS[key] = ORIGINAL_ROWS(*args, **kwargs)
    return copy.deepcopy(_ROWS[key])


def prepare(source, destination, context):
    global _folder
    destination = Path(destination)
    if destination.exists() or type(context) is not int:
        return ORIGINAL_PREPARE(source, destination, context)  # it refuses these
    key = (hashlib.sha256(Path(source).read_bytes()).hexdigest(), context)
    if key not in _PREPARED:
        counts = ORIGINAL_PREPARE(source, destination, context)
        if _folder is None:
            _folder = tempfile.TemporaryDirectory(prefix="ugin-roundmemo-")
        kept = Path(_folder.name) / f"{key[0]}-{context}.sqlite"
        shutil.copyfile(destination, kept)
        _PREPARED[key] = kept, copy.deepcopy(counts)
        return counts
    kept, counts = _PREPARED[key]
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, suffix=".sqlite")
    try:
        with os.fdopen(fd, "wb") as stream, kept.open("rb") as cached:
            shutil.copyfileobj(cached, stream)
        os.link(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)
    return copy.deepcopy(counts)


def enable(test):
    for target, replacement in (("ugin.studydata.rows", rows), ("ugin.modeldata.prepare", prepare)):
        patcher = mock.patch(target, replacement)
        patcher.start()
        test.addCleanup(patcher.stop)
