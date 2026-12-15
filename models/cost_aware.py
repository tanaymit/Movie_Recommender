"""E2: rerank Model B candidates with a fixed license-cost penalty."""
import json
import math
import numpy as np


class CostAwareRanker:
    def __init__(self, costs, weight, candidates=200):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("lambda must be finite and non-negative")
        if candidates < 20:
            raise ValueError("candidate pool must contain at least 20 items")
        self.costs = {str(mid): float(cost) for mid, cost in costs.items()
                      if not isinstance(cost, bool) and isinstance(cost, (int, float))
                      and math.isfinite(cost) and 0 <= cost <= 1_000_000}
        if not self.costs:
            raise ValueError("no valid license costs")
        self.weight = float(weight)
        self.candidates = candidates
        self.scale = float(np.percentile(list(self.costs.values()), 99)) or 1.0

    @classmethod
    def load(cls, path, weight):
        with open(path) as f:
            return cls(json.load(f), weight)

    def rank(self, candidates, n=20):
        def penalty(mid):
            # Missing prices get the maximum penalty, never a zero price.
            return min(self.costs[mid] / self.scale, 1.0) if mid in self.costs else 1.0
        return [mid for mid, _ in sorted(candidates,
                key=lambda pair: -(pair[1] - self.weight * penalty(pair[0])))[:n]]

    def recommend(self, model, uid, n=20):
        if self.weight == 0:
            return model.recommend(uid, n=n)
        candidates = model.scored_candidates(uid, n=max(n, self.candidates))
        return self.rank(candidates, n) if candidates else model.recommend(uid, n=n)

    def info(self):
        return {"lambda": self.weight, "candidates": self.candidates,
                "priced_movies": len(self.costs), "cost_p99": self.scale,
                "missing_price_penalty": 1.0}
