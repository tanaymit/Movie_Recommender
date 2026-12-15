"""User/Movie API: pure JSON parsing and a client over a fake HTTP session."""

import json

import pytest

from pipeline import fetch


class FakeResponse:
    def __init__(self, status_code, payload=None, bad_json=False, headers=None):
        self.status_code = status_code
        self._payload = payload
        self._bad_json = bad_json
        self.headers = headers or {}

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """Returns queued responses (or raises queued exceptions) and records URLs."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses, retries=2):
    sleeps = []
    c = fetch.ApiClient("http://api.test/", session=FakeSession(responses), retries=retries,
                        backoff_s=1, sleep=sleeps.append)
    c.sleeps = sleeps
    return c


# ---------------------------------------------------------------- parsing

def test_parse_movie_valid_and_genres_normalized():
    rec = fetch.parse_movie({"id": "heat+1995", "genres": None, "license_cost": 3})
    assert rec == {"id": "heat+1995", "genres": [], "license_cost": 3, "cost": 3}
    rec = fetch.parse_movie({"id": "x", "genres": [{"name": "Drama"}, "junk"]})
    assert rec["genres"] == [{"name": "Drama"}]


@pytest.mark.parametrize("obj", [None, [], "heat", {"message": "movie not found"},
                                 {"id": ""}, {"id": 5}, {"title": "no id"}])
def test_parse_movie_rejects(obj):
    assert fetch.parse_movie(obj) is None


def test_parse_user():
    assert fetch.parse_user({"user_id": 7, "age": 30}) == {"user_id": 7, "age": 30}
    assert fetch.parse_user({"user_id": "7"})["user_id"] == "7"
    for bad in ({"message": "user not found"}, {"user_id": None}, {"user_id": True},
                {"user_id": "abc"}, "7"):
        assert fetch.parse_user(bad) is None


def test_records_from_payload_list_and_dict():
    assert len(fetch.records_from_payload([{"user_id": 1}, {"message": "x"}], "user")) == 1
    assert fetch.records_from_payload({"id": "a"}, "movie") == [{"id": "a", "genres": []}]


# ----------------------------------------------------------------- client

def test_client_bulk_url_and_success():
    c = client([FakeResponse(200, [{"user_id": 1}])])
    assert c.get("user", [1, 2, 3]) == [{"user_id": 1}]
    assert c.session.urls == ["http://api.test/user/1,2,3"]


def test_client_retries_rate_limit_then_succeeds():
    c = client([FakeResponse(429), FakeResponse(503), FakeResponse(200, {"id": "a"})])
    assert c.get("movie", ["a"]) == {"id": "a"}
    assert c.sleeps == [1, 2]   # exponential backoff


def test_client_retries_timeouts_then_gives_up():
    c = client([TimeoutError("t1"), TimeoutError("t2"), TimeoutError("t3")])
    assert c.get("movie", ["a"]) is None
    assert len(c.session.urls) == 3


def test_client_does_not_retry_404_or_bad_json():
    c = client([FakeResponse(404)])
    assert c.get("user", [1]) is None and len(c.session.urls) == 1
    c = client([FakeResponse(200, bad_json=True)])
    assert c.get("user", [1]) is None


def test_client_default_base_url_from_config(monkeypatch):
    monkeypatch.setenv("TEAM24_API_URL", "http://example.invalid:9/")
    c = fetch.ApiClient(session=FakeSession([]))
    assert c.base_url == "http://example.invalid:9"


# ------------------------------------------------------------- batching

def test_fetch_to_jsonl_batches_and_counts(tmp_path):
    ids = [str(i) for i in range(1, 6)]
    responses = [FakeResponse(200, [{"user_id": 1}, {"user_id": 2}]),
                 FakeResponse(500), FakeResponse(500), FakeResponse(500),     # batch 2 fails
                 FakeResponse(200, [{"user_id": 5}, {"message": "not found"}])]
    c = client(responses)
    out = tmp_path / "users.jsonl"
    stats = fetch.fetch_to_jsonl("user", ids, str(out), client=c, batch_size=2, pause_s=0.1)
    assert (stats["records"], stats["failed_batches"], stats["rejected"], stats["batches"]) == \
        (3, 1, 1, 3)
    assert [json.loads(l)["user_id"] for l in out.read_text().splitlines()] == [1, 2, 5]
    assert c.session.urls[0].endswith("/user/1,2")
    assert c.session.urls[-1].endswith("/user/5")


def test_ids_from_raw(data_dir):
    users = fetch.ids_from_raw("user_id")
    assert users == ["1", "2", "3", "4", "5"]   # numeric order
    assert "heat+1995" in fetch.ids_from_raw("movie_id")


def test_ids_from_raw_empty(tmp_path):
    with pytest.raises(SystemExit):
        fetch.ids_from_raw("user_id", raw_dir=str(tmp_path))


def test_cli_routes_to_fetch(data_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(fetch, "fetch_to_jsonl",
                        lambda kind, ids, out, pause_s, resume: calls.append((kind, list(ids), out)))
    fetch.main(["users", "--max-id", "3"])
    fetch.main(["movies", "--ids", "a,b"])
    fetch.main(["movies", "--from-data"])
    assert calls[0][:2] == ("user", ["1", "2", "3"])
    assert calls[0][2].endswith("raw/users.jsonl")
    assert calls[1][:2] == ("movie", ["a", "b"])
    assert len(calls[2][1]) == 6
    with pytest.raises(SystemExit):
        fetch.main(["movies", "--max-id", "3"])


def test_ids_are_url_encoded_but_plus_is_kept():
    c = client([FakeResponse(200, [])])
    c.get("movie", ["the+shining+1980", "a/b?c#d,e"])
    assert c.session.urls == ["http://api.test/movie/the+shining+1980,a%2Fb%3Fc%23d%2Ce"]


def test_retry_after_header_is_honoured_and_capped():
    c = client([FakeResponse(429, headers={"Retry-After": "7"}),
                FakeResponse(503, headers={"Retry-After": "9999"}),
                FakeResponse(200, [])])
    c.max_retry_after_s = 60
    assert c.get("user", [1]) == []
    assert c.sleeps == [7.0, 60]


def test_bulk_404_is_split_until_only_the_unknown_id_is_lost():
    class Api:
        """404s any request that contains the unknown ID."""
        urls = []

        def get(self, url, timeout=None):
            self.urls.append(url)
            ids = url.rsplit("/", 1)[1].split(",")
            if "bad" in ids:
                return FakeResponse(404)
            return FakeResponse(200, [{"user_id": int(i)} for i in ids])

    c = fetch.ApiClient("http://api.test", session=Api(), sleep=lambda s: None)
    stats = fetch.Counter()
    recs = fetch.fetch_batch(c, "user", ["1", "2", "bad", "4", "5"], stats)
    assert sorted(r["user_id"] for r in recs) == [1, 2, 4, 5]
    assert stats["not_found"] == 1 and stats["failed_batches"] == 0


def test_resume_skips_ids_already_fetched(tmp_path):
    out = tmp_path / "users.jsonl"
    out.write_text(json.dumps({"user_id": 1}) + "\nnot json\n" + json.dumps({"user_id": 2}) + "\n")
    c = client([FakeResponse(200, [{"user_id": 3}])])
    stats = fetch.fetch_to_jsonl("user", ["1", "2", "3"], str(out), client=c, pause_s=0)
    assert c.session.urls == ["http://api.test/user/3"]
    assert stats["skipped_existing"] == 2
    assert [json.loads(l)["user_id"] for l in out.read_text().splitlines()] == [1, 2, 3]
    c = client([FakeResponse(200, [{"user_id": 1}])])
    fetch.fetch_to_jsonl("user", ["1"], str(out), client=c, pause_s=0, resume=False)
    assert out.read_text().count("\n") == 1     # --refresh rewrites from scratch


def test_mostly_failed_fetch_keeps_previous_file(tmp_path):
    out = tmp_path / "movies.jsonl"
    out.write_text(json.dumps({"id": "old", "genres": []}) + "\n")
    c = client([FakeResponse(500)] * 6, retries=2)
    with pytest.raises(fetch.FetchFailed):
        fetch.fetch_to_jsonl("movie", ["a+1990", "b+1991"], str(out), client=c, batch_size=1,
                             pause_s=0, resume=False)
    assert json.loads(out.read_text())["id"] == "old"
    assert not (tmp_path / "movies.jsonl.tmp").exists()


# ------------------------------------------- 400 "not found", invalid ids

class NotFoundApi:
    """Course API behaviour: any unknown id makes the whole bulk call 400 not-found."""

    def __init__(self, unknown=(), status=400, message="movie not found"):
        self.unknown, self.status, self.message = set(unknown), status, message
        self.urls = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        ids = url.rsplit("/", 1)[1].split(",")
        if self.unknown & set(ids):
            return FakeResponse(self.status, {"message": self.message})
        return FakeResponse(200, [{"id": i} for i in ids])


def test_bulk_400_not_found_splits_and_records_only_unknown(tmp_path):
    api = NotFoundApi(unknown={"zzz+1999"})
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    out = tmp_path / "movies.jsonl"
    ids = ["a+1990", "b+1991", "zzz+1999", "d+1993", "e+1994"]
    stats = fetch.fetch_to_jsonl("movie", ids, str(out), client=c, pause_s=0)
    got = [json.loads(l)["id"] for l in out.read_text().splitlines()]
    assert sorted(got) == ["a+1990", "b+1991", "d+1993", "e+1994"]
    assert (stats["fetched"], stats["not_found"], stats["invalid_ids"], stats["failed_batches"]) \
        == (4, 1, 0, 0)


def test_404_still_not_found_and_message_is_case_insensitive():
    for status, msg in ((404, "whatever"), (400, "User Not Found"), (404, "Movie NOT FOUND")):
        c = fetch.ApiClient("http://api.test", sleep=lambda s: None,
                            session=FakeSession([FakeResponse(status, {"message": msg})]))
        assert c.request("user", ["1"]) == ("not_found", None)
    c = client([FakeResponse(404)])
    assert c.request("user", ["1"]) == ("not_found", None)


@pytest.mark.parametrize("resp", [FakeResponse(400, {"message": "bad request"}),
                                  FakeResponse(400, {"error": "not found"}),
                                  FakeResponse(400, bad_json=True),
                                  FakeResponse(400, ["not found"]),
                                  FakeResponse(400)])
def test_400_without_not_found_message_is_an_error(resp):
    c = client([resp])
    assert c.request("movie", ["a+1990"]) == ("failed", None)
    assert len(c.session.urls) == 1          # not retried


def test_invalid_ids_are_skipped_and_counted(tmp_path):
    api = NotFoundApi()
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    ids = ["ok+1990", "bad/slash", "has,comma", "white space", "ok2+1991"]
    stats = fetch.fetch_to_jsonl("movie", ids, str(tmp_path / "m.jsonl"), client=c, pause_s=0)
    assert stats["invalid_ids"] == 3 and stats["fetched"] == 2
    assert api.urls == ["http://api.test/movie/ok+1990,ok2+1991"]

    class UserApi(NotFoundApi):
        def get(self, url, timeout=None):
            self.urls.append(url)
            return FakeResponse(200, [{"user_id": int(i)} for i in url.rsplit("/", 1)[1].split(",")])
    api = UserApi()
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    stats = fetch.fetch_to_jsonl("user", ["1", "0", "abc", "-5", "7"], str(tmp_path / "u.jsonl"),
                                 client=c, pause_s=0)
    assert stats["invalid_ids"] == 3 and stats["fetched"] == 2
    assert api.urls == ["http://api.test/user/1,7"]


def test_not_found_only_batches_do_not_trip_failed_guard(tmp_path):
    ids = [f"m{i}+2000" for i in range(6)]
    api = NotFoundApi(unknown=set(ids))              # every id unknown
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    out = tmp_path / "movies.jsonl"
    out.write_text(json.dumps({"id": "old", "genres": []}) + "\n")
    stats = fetch.fetch_to_jsonl("movie", ids, str(out), client=c, batch_size=2, pause_s=0)
    assert stats["not_found"] == 6 and stats["failed_batches"] == 0 and stats["fetched"] == 0
    assert json.loads(out.read_text())["id"] == "old"     # file replaced normally, old kept


# --------------------------------- M4 O3/O4: junk IDs, not-found list, pacing

def test_plausible_movie_ids_match_catalog_slugs_not_random_junk():
    for real in ("the+shawshank+redemption+1994", "pride++prejudice+2005",
                 "...and+justice+for+all+1979", "divine+intervention+", "+laventure+2008"):
        assert fetch.plausible_movie_id(real), real
    for junk in ("AU0ItcbwV4ZtdJkKiG", "zhz1l5b0745", "4qy9Y4oZcG", "Gladiator+2000"):
        assert not fetch.plausible_movie_id(junk), junk


def test_implausible_movie_ids_are_not_requested(tmp_path):
    api = NotFoundApi()
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    stats = fetch.fetch_to_jsonl("movie", ["heat+1995", "AU0ItcbwV4ZtdJkKiG", "zhz1l5b0745"],
                                 str(tmp_path / "m.jsonl"), client=c, pause_s=0)
    assert api.urls == ["http://api.test/movie/heat+1995"]
    assert stats["implausible_ids"] == 2 and stats["fetched"] == 1


def test_not_found_ids_are_remembered_and_not_asked_again(tmp_path):
    out = tmp_path / "movies.jsonl"
    ids = ["a+1990", "typo+19994", "b+1991"]
    api = NotFoundApi(unknown={"typo+19994"})
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    fetch.fetch_to_jsonl("movie", ids, str(out), client=c, pause_s=0, now=1_000_000)
    assert "typo+19994\t1000000" in (tmp_path / "movies.jsonl.not_found").read_text()

    # Next day: a, b are in the output, typo is on the not-found list -> no request at all.
    api.urls.clear()
    stats = fetch.fetch_to_jsonl("movie", ids + ["c+1992"], str(out), client=c, pause_s=0,
                                 now=1_000_000 + 86400)
    assert api.urls == ["http://api.test/movie/c+1992"]
    assert stats["skipped_not_found"] == 1 and stats["skipped_existing"] == 2
    # The entry keeps its first-seen time (so it does expire), not the time of this run.
    assert "typo+19994\t1000000" in (tmp_path / "movies.jsonl.not_found").read_text()


def test_not_found_entries_expire_and_refresh_ignores_them(tmp_path):
    out = tmp_path / "movies.jsonl"
    (tmp_path / "movies.jsonl.not_found").write_text("late+2026\t1000000\nbroken line\n")
    api = NotFoundApi()
    c = fetch.ApiClient("http://api.test", session=api, sleep=lambda s: None)
    day = 86400
    fetch.fetch_to_jsonl("movie", ["late+2026"], str(out), client=c, pause_s=0,
                         now=1_000_000 + 5 * day)
    assert api.urls == []                                     # within the TTL: skipped
    fetch.fetch_to_jsonl("movie", ["late+2026"], str(out), client=c, pause_s=0,
                         now=1_000_000 + (fetch.NOT_FOUND_TTL_DAYS + 1) * day)
    assert api.urls == ["http://api.test/movie/late+2026"]    # expired: asked again, found
    api.urls.clear()
    (tmp_path / "movies.jsonl.not_found").write_text("late+2026\t1000000\n")
    fetch.fetch_to_jsonl("movie", ["late+2026"], str(out), client=c, pause_s=0, resume=False,
                         now=1_000_000)
    assert api.urls == ["http://api.test/movie/late+2026"]    # --refresh asks for everything


def test_split_requests_are_paced():
    """Nov 30: ~470k unpaced split requests starved the app's live profile lookups (O3)."""
    ids = [f"m{i}+2000" for i in range(4)]
    api = NotFoundApi(unknown=set(ids))
    sleeps = []
    c = fetch.ApiClient("http://api.test", session=api, sleep=sleeps.append)
    stats, missing = fetch.Counter(), []
    fetch.fetch_batch(c, "movie", ids, stats, missing, split_pause_s=0.1)
    assert len(api.urls) == 7                     # 1 + 2 + 4 requests for 4 unknown IDs
    assert sleeps == [0.1] * 6                    # every split request waited first
    assert sorted(missing) == sorted(ids) and stats["split_requests"] == 6
