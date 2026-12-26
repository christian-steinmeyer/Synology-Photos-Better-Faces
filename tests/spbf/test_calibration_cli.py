import json
import os

import pytest

from spbf import headless


@pytest.fixture
def commands(tmp_path, monkeypatch):
    account = {
        "id": "test",
        "username": "u",
        "password_env": "PASS_TEST",
        "spaces": ["personal"],
    }
    monkeypatch.setenv("SPBF_ACCOUNTS_JSON", json.dumps({"accounts": [account]}))
    monkeypatch.setenv("PASS_TEST", "dummy")
    monkeypatch.setenv("SYNOLOGY_URL", "https://nas.invalid")
    monkeypatch.setenv("SPBF_DATA_DIR", str(tmp_path))
    calls = []

    def record(command, *, env, check):
        assert check
        calls.append((command[3:], env))

    monkeypatch.setattr(headless.subprocess, "run", record)
    return calls


def test_seeds_and_floors(commands):
    headless.main(["calibrate-routing", "--seeds", "0", "7", "0", "--floors", ".55"])
    assert commands[0][0] == [
        "calibrate-routing",
        "--space",
        "personal",
        "--floors",
        "0.55",
        "--seeds",
        "0",
        "7",
    ]


def test_threshold_combinations_are_isolated(commands, monkeypatch):
    monkeypatch.setenv("SPBF_OUTLIER_MIN_DETECTION", "0.8")
    headless.main(
        [
            "calibrate-outliers",
            "--min-detection",
            ".7",
            ".95",
            ".70",
            "--min-remaining",
            "5",
            "10",
            "--max-similarity",
            "-0.1",
            "--min-cohesion",
            ".4",
            "--min-cluster-size",
            "4",
        ]
    )
    assert len(commands) == 4
    assert {
        (env["SPBF_OUTLIER_MIN_DETECTION"], env["SPBF_OUTLIER_MIN_REMAINING"])
        for _, env in commands
    } == {("0.7", "5"), ("0.7", "10"), ("0.95", "5"), ("0.95", "10")}
    for _, env in commands:
        assert env["SPBF_OUTLIER_MAX_SIMILARITY"] == "-0.1"
        assert env["SPBF_OUTLIER_MIN_CLUSTER_SIZE"] == "4"
        assert env["SYNOPTICON_CROSSREF__MIN_COHESION"] == "0.4"
    assert os.environ["SPBF_OUTLIER_MIN_DETECTION"] == "0.8"
    headless.main(["calibrate-outliers"])
    assert len(commands) == 5
    assert commands[-1][1]["SPBF_OUTLIER_MIN_DETECTION"] == "0.8"


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--min-detection", "nan"),
        ("--max-similarity", "1.1"),
        ("--min-remaining", "0"),
        ("--min-cluster-size", "1"),
        ("--min-cohesion", "-1.1"),
        ("--seeds", "-1"),
    ],
)
def test_bad_sweeps_fail_before_start(commands, option, value):
    command = "calibrate-routing" if option == "--seeds" else "calibrate-outliers"
    with pytest.raises(SystemExit) as exc:
        headless.main([command, option, value])
    assert exc.value.code == 2
    assert not commands


def test_clustering_options(commands):
    headless.main(
        ["calibrate-clustering", "--edges", ".4", ".6", "--review-floors", ".55"]
    )
    assert json.loads(commands[0][0][0]) == [[0.4, 0.6], [0.55]]
    for option in ("--edges", "--review-floors"):
        with pytest.raises(SystemExit):
            headless.main(["calibrate-clustering", option, "nan"])
    assert len(commands) == 1


def test_compare_clustering_options(commands):
    headless.main(["compare-clustering", "--edge", ".52", "--margin", ".1"])
    assert json.loads(commands[0][0][0]) == {
        "edge": .52, "margin": .1, "support": .45, "pair_floor": .4
    }
    for args in (["--support", "nan"], ["--edge", "2"], ["--pair-floor", ".7"]):
        with pytest.raises(SystemExit):
            headless.main(["compare-clustering", *args])
    assert len(commands) == 1


def test_hybrid_options(commands):
    headless.main(["compare-hybrid", "--edges", ".42", ".5", "--support", ".38"])
    options = json.loads(commands[0][0][0])
    assert options["edges"] == [.42, .5]
    assert options["support"] == .38
    for args in (["--core-floor", "nan"], ["--edges", "-1"], ["--pair-floor", ".7"]):
        with pytest.raises(SystemExit):
            headless.main(["compare-hybrid", *args])
    assert len(commands) == 1


def test_validity_options(commands):
    headless.main(["calibrate-validity", "--allow-single-detector", "--min-score", ".8"])
    options = json.loads(commands[0][0][0])
    assert options["allow_single_detector"] and options["min_score"] == .8
    for args in (["--min-secondary", "nan"], ["--min-pixels", "0"], ["--max-nose-offset", "2"],
                 ["--sample-size", "-1"], ["--support", ".1"]):
        with pytest.raises(SystemExit):
            headless.main(["calibrate-validity", *args])
    assert len(commands) == 1


def test_recovery_sizes(commands):
    headless.main(["calibrate-recovery", "--core-sizes", "100", "80", "100"])
    assert json.loads(commands[0][0][0])["core_sizes"] == [80, 100]
    for args in (["--min-support", "1"], ["--min-sharpness", "nan"], ["--core-sizes", "20"]):
        with pytest.raises(SystemExit):
            headless.main(["calibrate-recovery", *args])
