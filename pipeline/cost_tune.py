"""Select E2 lambda on an inner validation split, never the final test set."""
import json
import os
import random
import numpy as np
from pipeline import config
from pipeline.cost import load_license_costs
from pipeline.split import load_raw
from pipeline.tune import build_inner_split
from models.model_b.content_based import ContentBasedRecommender
from models.cost_aware import CostAwareRanker
from evaluation.eval_harness import ndcg_at_k, personalization


def sweep(model, relevant, costs, weights=(0, .1, .2, .3, .5, 1), max_users=3000):
    users = sorted(uid for uid in relevant if uid in model.user2idx)
    random.Random(24).shuffle(users)
    users = users[:max_users]
    if not users:
        raise ValueError("no known validation users")
    candidates = {uid: model.scored_candidates(uid, n=200) for uid in users}
    baseline = {uid: model.recommend(uid, n=20) for uid in users}
    rows = []
    for weight in weights:
        ranker = CostAwareRanker(costs, weight)
        lists = [ranker.rank(candidates[uid]) if weight and candidates[uid] else baseline[uid]
                 for uid in users]
        prices = [costs[mid] for recs in lists for mid in recs if mid in costs]
        total = sum(map(len, lists))
        rows.append({"lambda": weight,
                     "ndcg_at_20": float(np.mean([ndcg_at_k(r, relevant[u], 20)
                                                 for u, r in zip(users, lists)])),
                     "personalization": personalization([set(r) for r in lists], pairs=300),
                     "mean_list_license_cost": float(np.mean(prices)) if prices else None,
                     "price_coverage": len(prices) / total if total else 0})
    base = next(row for row in rows if row['lambda'] == 0)
    ok = [r for r in rows if r['lambda'] > 0 and r['price_coverage'] >= .99
          and r['ndcg_at_20'] >= base['ndcg_at_20'] - .02 and r['personalization'] >= .30
          and r['mean_list_license_cost'] < base['mean_list_license_cost']]
    best = min(ok, key=lambda r: (r['mean_list_license_cost'], r['lambda'])) if ok else None
    return {"validation_users": len(users), "grid": rows, "selected": best,
            "selection": "Lowest mean list cost; NDCG loss <= .02; personalization >= .30; price coverage >= .99",
            "cost_note": "List-price proxy, not observed cost per play"}


def add_arguments(p):
    p.add_argument('--output', required=True)
    p.add_argument('--max-users', type=int, default=3000)
    p.add_argument('--pop-weight', type=float, default=1.0)


def run(args):
    with open(os.path.join(config.processed_dir(), 'split_meta.json')) as f:
        meta = json.load(f)
    # load_raw: the same time sanity check and youth filter as the split.
    ratings, watches, _ = load_raw(config.raw_dir(), meta.get('since'))
    fit, val, split = build_inner_split(ratings, watches, meta['cutoff_time'],
                                      rule=meta.get('test_rule', 'm1'))
    model = ContentBasedRecommender(pop_weight=args.pop_weight)
    model.train(fit)
    result = sweep(model, val, load_license_costs(), max_users=args.max_users)
    result.update(split=split, pop_weight=args.pop_weight)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    return result
