"""Local config validation; no NAS and no model downloads required."""
import json

import pytest

from spbf.headless import load_accounts


def test_two_personal_spaces_and_shared(tmp_path, monkeypatch):
    manifest = {"accounts": [
        {"id": "one", "username": "user1", "password_env": "PASS_1", "spaces": ["personal"]},
        {"id": "two", "username": "user2", "password_env": "PASS_2", "spaces": ["personal"]},
        {"id": "shared", "username": "service", "password_env": "PASS_SHARED", "spaces": ["shared"]},
    ]}
    path = tmp_path / "accounts.json"
    path.write_text(json.dumps(manifest))
    for key in ("PASS_1", "PASS_2", "PASS_SHARED"):
        monkeypatch.setenv(key, "a-secret")
    entries = load_accounts(path)
    assert len(entries) == 3
    assert [x["id"] for x in entries] == ["one", "two", "shared"]


def test_invalid_duplicate_account_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("PASS_1", "a-secret")
    account = {"id": "one", "username": "user", "password_env": "PASS_1", "spaces": ["personal"]}
    path = tmp_path / "accounts.json"
    path.write_text(json.dumps({"accounts": [account, account]}))
    with pytest.raises(ValueError, match="Duplicate account"):
        load_accounts(path)


def test_missing_secret_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("SPBF_NONEXISTENT_PASSWORD", raising=False)
    path = tmp_path / "accounts.json"
    path.write_text(json.dumps({"accounts": [
        {"id": "one", "username": "user", "password_env": "SPBF_NONEXISTENT_PASSWORD", "spaces": ["personal"]}
    ]}))
    with pytest.raises(ValueError, match="missing password"):
        load_accounts(path)

def test_compose_only_configuration(tmp_path, monkeypatch):
    from spbf.headless import account_environment
    monkeypatch.setenv("SPBF_ACCOUNTS_JSON", json.dumps({"accounts": [
        {"id": "one", "username": "user1", "password_env": "PASS_1", "spaces": ["personal"],
         "staging_person_ids": {"personal": 42}},
        {"id": "two", "username": "user2", "password_env": "PASS_2", "spaces": ["personal","shared"]}
    ]}))
    monkeypatch.setenv("PASS_1", "secret1")
    monkeypatch.setenv("PASS_2", "secret2")
    monkeypatch.setenv("SYNOLOGY_URL", "https://nas.example")
    entries = load_accounts()
    one = account_environment(entries[0], entries, data_root=tmp_path)
    two = account_environment(entries[1], entries, data_root=tmp_path)
    assert one["SYNOPTICON_NAS__PASSWORD"] == "secret1"
    assert one["SPBF_STAGING_PERSON_PERSONAL"] == "42"
    assert "SPBF_STAGING_PERSON_PERSONAL" not in two
    assert two["SYNOPTICON_NAS__PASSWORD"] == "secret2"
    assert two["SYNOPTICON_NAS__SPACES"] == '["personal", "shared"]'
    assert one["SYNOPTICON_STORAGE__DATA_DIR"] != two["SYNOPTICON_STORAGE__DATA_DIR"]


def _two_accounts_with_codes(monkeypatch):
    monkeypatch.setenv("SPBF_ACCOUNTS_JSON", json.dumps({"accounts": [
        {"id": "one", "username": "user1", "password_env": "PASS_1", "otp_env": "OTP_1",
         "spaces": ["personal"]},
        {"id": "two", "username": "user2", "password_env": "PASS_2", "otp_env": "OTP_2",
         "spaces": ["shared"]},
    ]}))
    for key, value in {"PASS_1": "secret1", "OTP_1": "111111", "PASS_2": "secret2",
                       "OTP_2": "222222", "SYNOLOGY_URL": "https://nas.example",
                       "SYNOPTICON_NAS__PASSWORD": "global-secret",
                       "SYNOPTICON_NAS__OTP_CODE": "333333",
                       "HTTPS_PROXY": "http://proxy:3128", "TZ": "Europe/Berlin"}.items():
        monkeypatch.setenv(key, value)
    return load_accounts()


def test_account_environment_holds_only_its_own_credentials(tmp_path, monkeypatch):
    from spbf.headless import account_environment
    entries = _two_accounts_with_codes(monkeypatch)
    env = account_environment(entries[0], entries, data_root=tmp_path)
    for key in ("PASS_1", "OTP_1", "PASS_2", "OTP_2", "SPBF_ACCOUNTS_JSON"):
        assert key not in env
    assert not {"secret2", "222222"} & set(env.values())
    assert env["SYNOPTICON_NAS__PASSWORD"] == "secret1"
    assert env["SYNOPTICON_NAS__OTP_CODE"] == "111111"
    assert env["HTTPS_PROXY"] == "http://proxy:3128"
    assert env["TZ"] == "Europe/Berlin"


def test_model_download_receives_no_account_credentials(tmp_path, monkeypatch):
    from spbf import headless
    from synopticon.pipeline import manifest
    _two_accounts_with_codes(monkeypatch)
    monkeypatch.setenv("SPBF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SPBF_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(manifest, "load_manifest", lambda models_dir: {})
    monkeypatch.setattr(headless, "run_pipeline", lambda *a, **k: None)
    envs = []
    monkeypatch.setattr(headless.subprocess, "run",
                        lambda cmd, env, check: envs.append((cmd[3:5], env)))
    assert headless.main(["once"]) == 0
    [(command, env)] = envs
    assert command == ["models", "download"]
    assert not {"secret1", "111111", "secret2", "222222",
                "global-secret", "333333"} & set(env.values())
    assert "SPBF_ACCOUNTS_JSON" not in env
    assert env["HTTPS_PROXY"] == "http://proxy:3128"


def _spawned(tmp_path, monkeypatch):
    """Child processes ``main`` would start, each exiting with 3."""
    from types import SimpleNamespace
    from spbf import headless
    _two_accounts_with_codes(monkeypatch)
    monkeypatch.setenv("SPBF_DATA_DIR", str(tmp_path))
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs["env"]))
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(headless.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("command", [
    ["eval", "grid", '{"edge_threshold":[0.5,0.55]}'],
    ["report", "--run-id", "4"],
], ids=["eval", "report"])
def test_exec_runs_the_command_as_the_named_account(command, tmp_path, monkeypatch):
    import sys
    from spbf import headless
    calls = _spawned(tmp_path, monkeypatch)

    assert headless.main(["exec", "two", *command]) == 3
    [(cmd, env)] = calls
    assert cmd == [sys.executable, "-m", "synopticon", *command]
    assert env["SYNOPTICON_STORAGE__DATA_DIR"] == str(tmp_path.resolve() / "two")
    assert env["SYNOPTICON_NAS__PASSWORD"] == "secret2"


@pytest.mark.parametrize("argv, reason", [
    (["one", "apply", "--apply"], "invalid choice: 'apply'"),
    (["one", "apply-all"], "invalid choice: 'apply-all'"),
    (["one", "recluster"], "invalid choice: 'recluster'"),
    (["nobody", "check"], "unknown account 'nobody'"),
], ids=["apply", "apply-all", "recluster", "unknown-account"])
def test_exec_refuses_before_spawning(argv, reason, tmp_path, monkeypatch, capsys):
    from spbf import headless
    calls = _spawned(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        headless.main(["exec", *argv])
    assert exc.value.code
    assert reason in capsys.readouterr().err
    assert calls == []


def test_shared_space_single_account(monkeypatch):
    monkeypatch.setenv("PASS_1", "secret")
    monkeypatch.setenv("SPBF_ACCOUNTS_JSON", json.dumps({"accounts": [
        {"id": "one", "username": "user1", "password_env": "PASS_1", "spaces": ["shared"]},
        {"id": "two", "username": "user2", "password_env": "PASS_1", "spaces": ["shared"]}
    ]}))
    with pytest.raises(ValueError, match="only one account"):
        load_accounts()


def test_failures_do_not_skip_other_accounts_or_spaces(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from spbf import headless

    def environment(account, accounts, *, data_root):
        if account["id"] == "broken":
            raise ValueError("SYNOLOGY_URL is required")
        return {"ACCOUNT": account["id"]}

    calls = []

    def run(cmd, env, check):
        calls.append(cmd[2:])
        return SimpleNamespace(returncode=int(cmd[-1] == "run"))

    monkeypatch.setattr(headless, "account_environment", environment)
    monkeypatch.setattr(headless.subprocess, "run", run)
    accounts = [{"id": "broken", "spaces": ["personal"]},
                {"id": "ok", "spaces": ["personal", "shared"]}]
    with pytest.raises(RuntimeError, match="broken, ok"):
        headless.run_pipeline(accounts, data_root=tmp_path, extract_limit=0)
    assert calls == [
        ["synopticon", "sync"],
        ["synopticon", "extract"],
        ["spbf.native_review", "run"],
        ["spbf.native_review", "report"],
    ]


def test_assignment_floors_are_account_local(tmp_path, monkeypatch):
    from spbf.headless import account_environment
    entries = _two_accounts_with_codes(monkeypatch)
    floors = {"personal:nearest:scrfd": .98}
    entries[0]["assignment_floors"] = floors
    monkeypatch.setenv("SPBF_ASSIGNMENT_FLOORS", json.dumps(floors))
    for account, expected in zip(entries, [floors, {}]):
        env = account_environment(account, entries, data_root=tmp_path)
        assert json.loads(env["SPBF_ASSIGNMENT_FLOORS"]) == expected


@pytest.mark.parametrize("value", [True, -1, 1.01, "0.95", float("nan")])
def test_invalid_assignment_floor(value):
    from spbf.routing import validate
    with pytest.raises(ValueError, match="assignment_floors"):
        validate({"personal:cluster:scrfd": value})


@pytest.mark.parametrize("value", ["nan", "inf", "-0.1", "1.01"])
def test_invalid_routing_floor(value):
    from spbf.headless import main

    with pytest.raises(SystemExit) as exc:
        main(["calibrate-routing", "--floors", value])
    assert exc.value.code == 2
