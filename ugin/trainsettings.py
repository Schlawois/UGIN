"""Bounded settings shared by owner approval, fixed workers and model review."""

import math

DEFAULTS = {
    "lr": 0.0003,
    "focus_domain": None,
    "seed": 271,
    "warmup": 100,
    "precision": "float32",
}


def validate(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULTS):
        raise ValueError("Exactly five training settings are required")
    result = dict(value)
    if (
        type(result["lr"]) not in (int, float)
        or not 0 < result["lr"] <= 0.01
        or not math.isfinite(result["lr"])
    ):
        raise ValueError("Invalid learning rate")
    for name, maximum in (("seed", 2**31 - 1), ("warmup", 1000000)):
        if type(result[name]) is not int or not 0 <= result[name] <= maximum:
            raise ValueError("Invalid " + name)
    if result["precision"] not in ("float32", "bfloat16"):
        raise ValueError("Unsupported training precision")
    focus = result["focus_domain"]
    if focus is not None and (
        not isinstance(focus, str)
        or not focus.strip()
        or len(focus.encode("utf-8")) > 100
        or any(ord(c) < 32 for c in focus)
    ):
        raise ValueError("Invalid focus domain")
    return result


def checkpoint_settings(value=None, batch=2, accumulate=1):
    for name, number, maximum in (
        ("batch", batch, 64),
        ("accumulate", accumulate, 1024),
    ):
        if type(number) is not int or not 1 <= number <= maximum:
            raise ValueError("Invalid " + name)
    settings = validate(DEFAULTS if value is None else value)
    focus = settings.pop("focus_domain")
    if focus is not None:
        settings["focus_domain"] = focus
    return {"batch": batch, "accumulate": accumulate, **settings}


def validate_checkpoint_settings(value):
    required = {"batch", "accumulate", "lr", "seed", "warmup", "precision"}
    if not isinstance(value, dict) or set(value) not in (
        required,
        required | {"focus_domain"},
    ):
        raise ValueError("Invalid checkpoint settings fields")
    settings = {name: value.get(name) for name in DEFAULTS}
    result = checkpoint_settings(settings, value["batch"], value["accumulate"])
    if value != result:
        raise ValueError("Noncanonical checkpoint settings")
    return result
