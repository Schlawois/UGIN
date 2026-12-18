"""Additional irreversible process-creation restriction for generated code.

The existing OS sandbox remains mandatory. This filter prevents untrusted pure
computational experiments from multiplying its per-process resource budgets
and keeps them away from kernel interfaces they never need (decision 16).
The syscall/architecture contract is implemented for the tested Linux x86-64.
"""

import ast

from .common import Denied
from .tools import sandbox_python as os_sandbox

PREFIX = r"""
import ctypes as _sct, platform as _spl
if _spl.machine().lower() not in ('x86_64', 'amd64'):
    raise RuntimeError('Generated-code process filter not validated on this architecture')
class _SF(_sct.Structure):
    _fields_ = [('code', _sct.c_ushort), ('jt', _sct.c_ubyte), ('jf', _sct.c_ubyte), ('k', _sct.c_uint)]
class _SP(_sct.Structure):
    _fields_ = [('len', _sct.c_ushort), ('filter', _sct.POINTER(_SF))]
_rules = [(0x20,0,0,4),(0x15,1,0,0xc000003e),(0x06,0,0,0x80000000),
          (0x20,0,0,0),(0x35,0,1,0x40000000),(0x06,0,0,0x00050001)]
# Process creation (clone, fork, vfork, clone3), plus the kernel surface that
# pure computation never needs: sockets, namespaces, mounts, io_uring, bpf,
# perf, userfaultfd, keyrings and ptrace.
for _nr in (56,57,58,435,41,53,272,308,165,166,155,425,426,427,321,298,323,248,249,250,101):
    _rules.extend([(0x15,0,1,_nr),(0x06,0,0,0x00050001)])
_rules.append((0x06,0,0,0x7fff0000))
_filters = (_SF * len(_rules))(*[_SF(*r) for r in _rules])
_program = _SP(len(_rules), _filters)
_libc = _sct.CDLL(None, use_errno=True)
_libc.prctl.argtypes = [_sct.c_int, _sct.c_ulong, _sct.c_ulong, _sct.c_ulong, _sct.c_ulong]
if _libc.prctl(38,1,0,0,0) or _libc.prctl(22,2,_sct.addressof(_program),0,0):
    raise RuntimeError('Unable to install the generated-code process filter')
"""


def sandbox_python(code, allowed=False, package_directory=None):
    if not allowed:
        raise Denied("Generated code requires an authorized OS sandbox")
    if not isinstance(code, str) or len(code.encode()) > 26000:
        raise Denied("Generated-code sandbox source budget exceeded")
    # Compiler directives contain no executable expressions, and must come first.
    lines = code.splitlines(keepends=True)
    future = []
    for node in ast.parse(code).body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if not isinstance(node, ast.ImportFrom) or node.module != "__future__":
            break
        end = node.end_lineno or node.lineno
        tail = lines[end - 1][node.end_col_offset :].strip()
        if node.col_offset or (tail and not tail.startswith("#")):
            raise Denied("Future directives must occupy separate source lines")
        directive = ast.get_source_segment(code, node)
        if directive is None:
            raise Denied("Unable to isolate compiler directive")
        future.append(directive + "\n")
        for index in range(node.lineno - 1, end):
            lines[index] = "\n"
    return os_sandbox(
        "".join(future) + "\n" + PREFIX + "\n" + "".join(lines),
        allowed=True,
        package_directory=package_directory,
    )
