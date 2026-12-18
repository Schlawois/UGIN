"""Konservative Arbeitsmengenschätzung, keine Messung oder OS-Speichergrenze."""

from .common import Denied

DEFAULT_MEMORY = 192 * 1024**2


def estimated_bytes(arch, batch, length):
    d, h, layers = arch.width, arch.heads, arch.layers
    parameters = 16 * (2 * 259 * d + arch.context * d + 12 * layers * d * d + 20 * layers * d)
    return (
        parameters
        + 24 * batch * h * layers * length**2
        + 256 * batch * length * d * layers
        + 16 * batch * length * 259
    )


def microbatch_size(arch, length, batch, memory_limit=DEFAULT_MEMORY):
    if (
        type(memory_limit) is not int
        or not 16 * 1024**2 <= memory_limit <= DEFAULT_MEMORY
    ):
        raise Denied("Trainingsbudget muss 16–192 MiB betragen.")
    for size in range(batch, 0, -1):
        if estimated_bytes(arch, size, length) <= memory_limit:
            return size
    raise Denied(
        "Schon ein Trainingsbeispiel überschreitet das geschätzte Speicherbudget."
    )
