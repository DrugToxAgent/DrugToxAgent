"""Test TOPIC_DEBATES extension to blackboard."""

from utils.blackboard import (
    TOPIC_ALL,
    TOPIC_DEBATES,
    _FILE_PATHS,
    publish,
    query,
)


def test_topic_debates_constant_exists():
    assert TOPIC_DEBATES == "debates"


def test_topic_debates_in_topic_all():
    assert TOPIC_DEBATES in TOPIC_ALL


def test_topic_debates_has_file_path():
    assert TOPIC_DEBATES in _FILE_PATHS
    assert "debates.json" in str(_FILE_PATHS[TOPIC_DEBATES])


def test_publish_and_query_debates(monkeypatch, tmp_path):
    monkeypatch.setitem(_FILE_PATHS, TOPIC_DEBATES, str(tmp_path / "debates.json"))
    run_id = "test-web-blackboard-debates"

    publish(
        run_id=run_id,
        topic=TOPIC_DEBATES,
        payload={"debates": [{"round": 1, "phase": "opening"}]},
        agent="consensus_agent",
    )

    results = query(TOPIC_DEBATES, run_id=run_id)

    assert results == [{"debates": [{"round": 1, "phase": "opening"}]}]
