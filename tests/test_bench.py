import json

import pytest

from observatory.bench import runner
from observatory.bench.metrics import auc, auc_ci, ece, recall_at_zero_fpr, score, wilson
from observatory.detect.models import Frame
from observatory.detect.vision import Usage, VisualAssessment


def test_auc_perfect_random_and_ties():
    assert auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auc([1, 0], [0.5, 0.5]) == 0.5
    assert auc([1, 1], [0.9, 0.8]) is None


def test_ece_is_zero_when_confidence_matches_frequency():
    assert ece([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)
    assert ece([0, 0], [0.9, 0.9]) == pytest.approx(0.9)


def test_score_counts_false_positives_on_real_videos_only():
    s = score([1, 1, 0, 0], [0.9, 0.5, 0.8, 0.1])
    assert s.recall_ai == 0.5
    assert s.false_positive_rate == 0.5
    assert s.inconclusive_rate == 0.25
    assert s.accuracy_when_decided == pytest.approx(2 / 3)


def test_wilson_is_honest_at_zero_and_matches_known_value():
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.17  # "0 of 20" still allows ~16%
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert wilson(0, 0) is None


def test_auc_ci_is_seeded_and_brackets_the_point_estimate():
    labels = [1] * 6 + [0] * 6
    probs = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.5, 0.35, 0.2, 0.2, 0.1, 0.05]
    ci = auc_ci(labels, probs)
    assert ci == auc_ci(labels, probs)  # deterministic
    assert ci[0] <= auc(labels, probs) <= ci[1] and ci[1] - ci[0] > 0.05
    assert auc_ci([1, 1], [0.9, 0.8]) is None


def test_recall_at_zero_fpr_uses_highest_real_score():
    assert recall_at_zero_fpr([1, 1, 1, 0, 0], [0.95, 0.7, 0.4, 0.6, 0.1]) == pytest.approx(2 / 3)


def test_score_reports_counts_and_intervals():
    s = score([1, 1, 0, 0], [0.9, 0.5, 0.8, 0.1])
    assert (s.n_ai, s.n_real, s.false_positives) == (2, 2, 1)
    assert s.false_positive_rate_ci[0] < 0.5 < s.false_positive_rate_ci[1]


def _cache(tmp_path, vid):
    d = tmp_path / "cache" / vid
    d.mkdir(parents=True)
    (d / "frames.json").write_text(json.dumps({"frames": [Frame(index=0, timestamp=1.0, file="f.jpg").model_dump()]}))


def test_run_resumes_and_report_writes_docs(tmp_path):
    rows = [
        {"id": "a1", "label": "ai", "height": "1080"},
        {"id": "r1", "label": "real", "height": "360"},
        {"id": "r2", "label": "real", "height": "1080"},
    ]
    for r in rows:
        _cache(tmp_path, r["id"])
    calls = []

    def fake(provider, model, frames, frame_dir):
        calls.append(frame_dir.name)
        if frame_dir.name == "r2":
            raise RuntimeError("model returned JSON outside the contract")
        p = 0.9 if frame_dir.name == "a1" else 0.1
        return VisualAssessment(ai_likelihood=p, findings=[], summary=""), Usage(100, 20, 1, 0.5)

    kw = dict(cache=tmp_path / "cache", results=tmp_path / "results", assess_with=fake)
    runner.run("groq", "m/x", rows, **kw)
    runner.run("groq", "m/x", rows, **kw)  # nothing new: errors are not retried by default
    assert calls == ["a1", "r1", "r2"]
    runner.run("groq", "m/x", rows, retry_errors=True, **kw)
    assert calls[-1] == "r2"

    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"groq/m/x": [1.0, 2.0]}))
    [summary] = runner.report(rows, results=tmp_path / "results", docs=tmp_path / "docs", prices_file=prices)
    assert summary["failures"] == 1 and summary["scores"]["auc"] == 1.0
    assert summary["cost_per_100_videos_usd"] == pytest.approx(0.014)
    assert "groq / `m/x`" in (tmp_path / "docs" / "benchmarks.md").read_text(encoding="utf-8")


def test_find_ai_score_handles_class_lists_and_keys():
    from observatory.bench.detectors import find_ai_score

    assert find_ai_score({"output": [{"classes": [{"class": "not_ai_generated", "score": 0.1}, {"class": "ai_generated", "score": 0.9}]}]}) == 0.9
    assert find_ai_score({"data": {"ai_generated": 0.3}}) == 0.3
    assert find_ai_score({"data": {"ai_generated": True}}) is None
    assert find_ai_score({"nothing": 1}) is None


def test_detector_scores_frames_and_merges(tmp_path, monkeypatch):
    from observatory.bench import detectors

    monkeypatch.setitem(detectors.SCORERS, "sightengine", lambda path: 0.9 if path.name == "a.jpg" else 0.6)
    frames = [Frame(index=0, timestamp=0, file="a.jpg"), Frame(index=1, timestamp=1, file="b.jpg")]
    result, usage = detectors.assess_with("sightengine", "genai", frames, tmp_path)
    assert 0.6 < result.ai_likelihood < 0.9 and usage.calls == 2
    assert [f.direction for f in result.findings] == ["ai", "neutral"]


# --- free tiers: pacing, quota stop, status ----------------------------------


class _RateLimited(Exception):
    status_code = 429


@pytest.mark.parametrize("exc", [
    _RateLimited("slow down"),
    RuntimeError("Rate limit reached for model in organization on tokens per day (TPD): Limit 500000"),
    RuntimeError("429 RESOURCE_EXHAUSTED. {'error': {'code': 429}}"),
    RuntimeError("sightengine: {'type': 'usage_limit', 'message': 'Daily usage limit reached'}"),
])
def test_quota_errors_are_recognised(exc):
    assert runner.is_quota_error(exc)


@pytest.mark.parametrize("exc", [RuntimeError("model returned JSON outside the contract"), ValueError("frame 4290 missing")])
def test_other_errors_are_not_quota(exc):
    assert not runner.is_quota_error(exc)


def test_run_stops_on_quota_without_recording_and_resumes(tmp_path):
    rows = [{"id": f"v{i}", "label": "ai" if i % 2 else "real", "height": "1080"} for i in range(4)]
    for r in rows:
        _cache(tmp_path, r["id"])
    calls, sleeps, budget = [], [], {"left": 2}

    def fake(provider, model, frames, frame_dir):
        if budget["left"] == 0:
            raise RuntimeError("Rate limit reached ... tokens per day (TPD)")
        budget["left"] -= 1
        calls.append(frame_dir.name)
        return VisualAssessment(ai_likelihood=0.5, findings=[], summary=""), Usage(100, 20, 1, 0.5)

    kw = dict(cache=tmp_path / "cache", results=tmp_path / "results", assess_with=fake, pace=3, sleep=sleeps.append)
    with pytest.raises(runner.QuotaReached, match="2 video"):
        runner.run("groq", "m", rows, **kw)
    path = runner.results_path("groq", "m", tmp_path / "results")
    assert [json.loads(l)["id"] for l in path.read_text().splitlines()] == ["v0", "v1"]  # no error rows
    assert sleeps == [3, 3]  # paced between calls, not before the first

    budget["left"] = 10  # next day
    runner.run("groq", "m", rows, **kw)
    assert calls == ["v0", "v1", "v2", "v3"]

    (st,) = runner.status(rows, tmp_path / "results")
    assert (st["scored"], st["failed"], st["left"], st["tokens_per_call"]) == (4, 0, 0, 120)


def test_max_videos_stops_a_run_early(tmp_path):
    from observatory.bench import runner
    rows = [{"id": f"v{i}", "label": "ai"} for i in range(5)]
    for r in rows:
        d = tmp_path / "cache" / r["id"]; d.mkdir(parents=True)
        runner._frames_file(r["id"], tmp_path / "cache").write_text(
            '{"frames": [{"index": 0, "timestamp": 0.5, "file": "frame_00.jpg"}]}', encoding="utf-8")
    from observatory.detect.vision import Usage, VisualAssessment
    fake = lambda *a, **k: (VisualAssessment(ai_likelihood=0.7, findings=[], summary=""), Usage(1, 1, 1))
    path = runner.run("groq", "m", rows, cache=tmp_path / "cache", results=tmp_path / "res", assess_with=fake, max_videos=2)
    assert len(path.read_text().splitlines()) == 2
    runner.run("groq", "m", rows, cache=tmp_path / "cache", results=tmp_path / "res", assess_with=fake, max_videos=2)
    assert len(path.read_text().splitlines()) == 4  # the next run resumes where the last stopped
