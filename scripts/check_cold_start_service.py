"""Check the fitted model through Flask's local test client."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import threading
import time

import numpy as np


def check(root):
    from serving.app import create_app
    from serving.config import ServingConfig
    from serving.model_loader import load_recommender
    from serving.user_profiles import ProfileStore
    # No COLD_START_API_URL: use cached and simulated profiles.
    config = ServingConfig(rec_model="pop", cold_start_model_path=str(root/"cold_start.pkl"),
                           cold_start_users_path=str(root/"users.jsonl"), cold_start_api_url="")
    recommender = load_recommender(config)
    app = create_app(recommender=recommender, config=config)
    logging.getLogger("recommendation_service").setLevel(logging.WARNING)
    model = recommender.cold_model
    profiles = recommender.profiles
    assert model is not None
    catalog = set(model.movie_ids)
    users = list(profiles.cache)[:300]
    assert len(users) > 0

    def request(uid):
        start = time.perf_counter()
        with app.test_client() as client:
            response = client.get(f"/recommend/{uid}")
            text = response.get_data(as_text=True)
        recs = text.split(",")
        assert response.status_code == 200 and len(recs) == 20
        assert len(set(recs)) == 20 and set(recs) <= catalog
        assert not any(c.isspace() for c in text)
        return (time.perf_counter()-start)*1000

    request(users[0])  # Exclude one-time Flask client import/setup.
    latencies = [request(uid) for uid in users]
    with ThreadPoolExecutor(max_workers=8) as executor:
        concurrent = list(executor.map(request, users))
    # Simulate a newly registered user's profile lookup.
    def fake_fetch(uid):
        return {"user_id":uid, "self_description_likes":"science fiction", "self_description_dislikes":"horror"}
    dynamic = ProfileStore(fetcher=fake_fetch)
    recommender.profiles = dynamic
    new_user_ms = request("999999999")
    assert dynamic.get("999999999")["self_description_likes"] == "science fiction"
    assert recommender.recommend("999999999") != model.recommend()
    dynamic.close()
    gate = threading.Event()
    def stalled_fetch(uid):
        gate.wait(2)
        return None
    stalled = ProfileStore(fetcher=stalled_fetch)
    recommender.profiles = stalled
    try:
        slow_api_ms = request("999999998")
        assert slow_api_ms < 600
    finally:
        gate.set()
        stalled.close()
        recommender.profiles = profiles
    result = dict(scope="Local Flask test client, fitted model, simulated profile API",
                  sequential_requests=len(users), sequential_p95_ms=float(np.percentile(latencies,95)),
                  concurrent_requests=len(users), concurrent_clients=8, concurrent_p95_ms=float(np.percentile(concurrent,95)),
                  new_user_profile_fetch_ms=new_user_ms, stalled_profile_api_response_ms=slow_api_ms,
                  all_responses_valid=True)
    (root/"service_check.json").write_text(json.dumps(result, indent=2))
    profiles.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cold_start_experiment"))
    args=parser.parse_args()
    check(args.data.resolve())
