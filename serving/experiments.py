"""
Deterministic variant assignment for online experiments (M3, X3).

An experiment splits users between a control arm and one or more treatment
arms. The assignment needs three properties, and all three come from hashing
rather than from stored state:

    stable       a user always lands in the same arm, so one user cannot
                 contribute to both. The graders usually ask for a given user
                 once, but nothing guarantees it.
    stateless    no table to persist, so the arm survives a worker restart, a
                 blue/green swap, and a second app container on another host.
    independent  two experiments running at once must not correlate, or
                 neither can be read. The experiment name goes into the hash,
                 so a user can be control in E1 and treatment in E2.

Why not reuse the routes we already have: recommend_with_route() in
serving/model_loader.py returns cold_start when a profile was used and
cold_start_popular when none arrived in time, which looks like a ready-made
A/B. It is not. A user lands in cold_start_popular *because* their profile was
missing or the User API was slow, which correlates with how new that user is,
so the comparison is observational and confounded. An experiment has to assign
the arm before looking at whether the profile is available.

Nothing here does I/O or touches Flask. serving/app.py calls assign() once per
request and passes the answer down. With no experiment configured
(EXPERIMENT_NAME="") the app never calls this module at all.
"""

import hashlib
from dataclasses import dataclass

# Shares are held in basis points so a 0.5% canary is expressible and the
# comparison in assign() stays integer-only.
BASIS_POINTS = 10_000

# "all" enrolls every valid request; "cold" enrolls only users the model has
# never seen, which is what E1 needs -- known users keep today's behaviour
# and the graded traffic is barely touched.
SCOPES = ("all", "cold", "known")

# Variant names the serving path gives a behaviour to. An experiment opts in
# by naming an arm one of these; any other name is measured but served
# exactly as usual, which is what a pure holdout wants.
#
# NO_SELF_DESCRIPTION is E1's control arm: a cold user assigned to it gets the
# popularity list instead of the self-description ranking, and no profile is
# fetched for them at all. The behaviour lives in
# serving/model_loader.recommend_with_route; keeping the *name* meaningful is
# what stops an experiment's arms and the code drifting apart.
NO_SELF_DESCRIPTION = "no_self_description"
COST_AWARE = "cost_aware"
# DIVERSIFIED is E3's treatment arm (M4 fairness, R2): the ranked list is spread
# across a larger candidate pool so the same few titles stop taking three quarters
# of every delivered slot. The behaviour lives in serving/diversify.py and is
# applied in recommend_with_route, like the other two.
DIVERSIFIED = "diversified"
BEHAVIOUR_VARIANTS = (NO_SELF_DESCRIPTION, COST_AWARE, DIVERSIFIED)

# pipeline/experiment.py keys its result dicts by arm name alongside the
# statistics, so an arm called "z" or "p_value" would overwrite one. Rejecting
# those names here means a bad spec fails at container start, not after the
# observation window has already been spent producing a corrupted report.
RESERVED_VARIANT_NAMES = frozenset({
    "difference", "relative_difference", "ci95", "z", "p_value", "test", "note",
    "hits", "n", "rate", "mann_whitney", "bootstrap", "mean_difference",
})


def parse_variants(spec):
    """
    Parse "control:20,treatment:80" into (("control", 2000), ("treatment", 8000)).

    Shares are percentages and must add up to 100, so a typo that would
    silently leave part of the traffic unassigned fails at startup instead.
    """
    variants = []
    seen = set()
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, share = part.partition(":")
        name, share = name.strip(), share.strip()
        if not sep:
            raise ValueError(f"variant {part!r} has no share; expected e.g. control:20")
        if not name:
            raise ValueError(f"variant {part!r} has an empty name")
        if name in seen:
            raise ValueError(f"variant {name!r} appears twice")
        if name in RESERVED_VARIANT_NAMES:
            raise ValueError(f"variant {name!r} is a reserved name (it would collide with a "
                             f"statistic in the analysis output); pick another")
        try:
            points = round(float(share) * 100)
        except ValueError:
            raise ValueError(f"variant {name!r} has a non-numeric share {share!r}") from None
        if points <= 0:
            raise ValueError(f"variant {name!r} has share {share!r}; shares must be positive")
        seen.add(name)
        variants.append((name, points))
    if not variants:
        raise ValueError("no variants given; expected e.g. 'control:20,treatment:80'")
    total = sum(points for _, points in variants)
    if total != BASIS_POINTS:
        raise ValueError(f"variant shares add up to {total / 100:g}%, expected 100%")
    return tuple(variants)


@dataclass(frozen=True)
class Experiment:
    """One running experiment. Built once at startup from ServingConfig."""

    name: str
    variants: tuple
    salt: str = ""
    scope: str = "all"

    def __post_init__(self):
        if not self.name:
            raise ValueError("an experiment needs a name")
        if not self.variants:
            raise ValueError(f"experiment {self.name!r} has no variants")
        if self.scope not in SCOPES:
            raise ValueError(f"scope {self.scope!r} is not one of {', '.join(SCOPES)}")

    @classmethod
    def from_spec(cls, name, spec, salt="", scope="all"):
        """Build from the raw env strings; returns None when no name is set."""
        if not (name or "").strip():
            return None
        return cls(name=name.strip(), variants=parse_variants(spec),
                   salt=salt or "", scope=(scope or "all").strip().lower())

    @property
    def variant_names(self):
        return tuple(name for name, _ in self.variants)

    def enrolls(self, cold):
        """Whether a request from a cold (True) or known (False) user is in scope."""
        return self.scope == "all" or (bool(cold) if self.scope == "cold" else not cold)

    def assign(self, user_id):
        """
        The arm this user belongs to: the same answer every time, from no state.

        The salt and the experiment name are both inside the digest, so two
        experiments split the same population differently and re-salting an
        experiment reshuffles it.
        """
        key = f"{self.salt}:{self.name}:{user_id}".encode("utf-8")
        point = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % BASIS_POINTS
        upto = 0
        for name, share in self.variants:
            upto += share
            if point < upto:
                return name
        # Unreachable: parse_variants guarantees the shares sum to BASIS_POINTS.
        return self.variants[-1][0]
