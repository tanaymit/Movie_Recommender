"""Boundary checks. Optional bad fields become null; bad IDs reject a record."""

import math
import re

UID = re.compile(r"[1-9][0-9]{0,9}\Z", re.ASCII)
MID = re.compile(r"[^/,\s]+\Z")


def valid_user_id(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (str, int))
        and bool(UID.fullmatch(str(value)))
    )


def valid_movie_id(value):
    return isinstance(value, str) and bool(MID.fullmatch(value)) and len(value) <= 512


def number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def user_record(obj):
    errors = []
    if not isinstance(obj, dict) or not valid_user_id(obj.get("user_id")):
        return None, ["user_id"]
    out = dict(obj)
    if "age" in out and out["age"] is not None:
        if (
            not isinstance(out["age"], int)
            or isinstance(out["age"], bool)
            or not 0 <= out["age"] <= 120
        ):
            errors.append("age")
            out["age"] = None
    for key in (
        "gender",
        "occupation",
        "self_description_likes",
        "self_description_dislikes",
    ):
        value = out.get(key)
        if value is not None and not isinstance(value, str):
            errors.append(key)
            out[key] = None
        elif isinstance(value, str) and len(value) > 4096:
            errors.append(key + ".length")
            out[key] = value[:4096]
    return out, errors


def movie_record(obj):
    if not isinstance(obj, dict) or not valid_movie_id(obj.get("id")):
        return None, ["id"]
    out, errors = dict(obj), []
    genres = obj.get("genres")
    if not isinstance(genres, list):
        errors.append("genres")
        out["genres"] = []
    else:
        out["genres"] = [
            g
            for g in genres
            if isinstance(g, dict)
            and isinstance(g.get("name"), str)
            and g["name"].strip()
        ]
        if len(out["genres"]) != len(genres):
            errors.append("genres.item")
    for key in ("overview", "title", "original_title"):
        if key in out and out[key] is not None and not isinstance(out[key], str):
            errors.append(key)
            out[key] = None
    # Spec: cost. Live API: license_cost. Keep a common downstream name.
    if "cost" not in out and "license_cost" in out:
        out["cost"] = out["license_cost"]
    if "cost" not in out:
        errors.append("cost.missing")
    elif not number(out["cost"]) or out["cost"] < 0:
        errors.append("cost")
        out["cost"] = None
    return out, errors


def recommendation_errors(ids, catalog=None, k=20):
    if not isinstance(ids, (list, tuple)) or not 1 <= len(ids) <= k:
        return ["recommendations.length"]
    errors = []
    if any(not valid_movie_id(x) for x in ids):
        errors.append("recommendations.id")
    if len({str(x) for x in ids}) != len(ids):
        errors.append("recommendations.duplicate")
    if catalog is not None and any(str(x) not in catalog for x in ids):
        errors.append("recommendations.unknown")
    return errors
