"""Exercise the real startup path and failures missed by isolated helper tests."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import torch

from ml.training import post_audit_c0_attempts as attempts

ROOT = Path(__file__).resolve().parents[2]


def test_actual_c0_constructor_writes_pristine_initial_checkpoint(tmp_path, monkeypatch):
    from scripts import real_s1_train as train
    from ml.training.post_audit_campaign import c0_train_argv

    monkeypatch.setattr(train, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setenv("MARINEX_CONSTRUCT_ONLY", "1")
    data = Path(__import__("os").environ.get("MARINEX_DATA_ROOT", str(Path.home() / "marinex_data")))
    hn = data / "processed/hard_negatives/real_s1_v1_lookalike_dark_v1.json"
    if not hn.is_file():
        pytest.skip("local real TRAIN collection unavailable")
    argv = c0_train_argv(ROOT, hn)[3:]
    argv[argv.index("--experiments-root") + 1] = str(tmp_path)
    argv[argv.index("--experiment") + 1] = "startup_cpu"
    args = train.parse_args(argv + ["--device", "cpu"])
    run = tmp_path / args.experiment
    run.mkdir()
    (run / "attempt_5.spawn.json").write_text("{}")
    (run / "supervisor.log").touch()
    rows = train.available_rows(train.MANIFEST_CSV)
    split = json.loads(train.SPLIT_JSON.read_text())
    mapping = {sid: key.upper() for key, ids in split["splits"].items() for sid in ids}
    result = train.train_experiment(args, rows, mapping, split)
    ck = torch.load(result / "checkpoints/checkpoint_last.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == 0 and not ck["history"]
    assert not ck["optimizer_state_dict"]["state"]
    assert "campaign_rng_v1" in ck and "dataset_rng_v1" in ck
    assert ck["config"]["batch_size"] == 2 and ck["config"]["effective_batch_size"] == 2
    assert ck["config"]["pos_weight"] == pytest.approx(69.91292349380322)
    torch.manual_seed(42)
    expected = train.build_model("unet", in_channels=2, num_classes=1, base_features=32)
    for key, value in expected.state_dict().items():
        assert torch.equal(value, ck["model_state_dict"][key]), key
    assert torch.equal(torch.get_rng_state(), ck["campaign_rng_v1"]["torch_cpu"])
    assert not (result / "DONE").exists()
    args.new, args.resume, args.require_resume = False, True, True
    train.train_experiment(args, rows, mapping, split)
    assert not (result / "history.csv").exists()


def test_dataset_augmentation_and_next_update_survive_epoch_restart(tmp_path, monkeypatch):
    import numpy as np
    from ml.data.real.dataset import RealS1Dataset
    from ml.training.campaign_rng import restore_dataset_rng
    from ml.training.post_audit_train_resume import apply_campaign_resume
    from scripts.real_s1_train import Experiment

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def stack():
        torch.manual_seed(42)
        model = torch.nn.Conv2d(2, 1, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        ds = RealS1Dataset([], ["TRAIN"], tile=16, augment=True, seed=42, worker_seed_fix=True)
        rng = np.random.RandomState(92)
        for sid in ("a", "b", "c", "d"):
            ds.items.append({"sample_id": sid, "klass": "oil", "split": "TRAIN", "cached": False, "pos_origins": []})
            ds._cache[sid] = (rng.uniform(-40, -5, (32, 32, 2)).astype("float32"), rng.randint(0, 2, (32, 32)).astype("uint8"))
        return model, opt, sched, ds

    def step(model, opt, ds, epoch):
        ds.set_epoch(epoch)
        x, y, meta = next(iter(torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True)))
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        return x, y, meta["sample_id"], float(loss.detach())

    model, opt, sched, ds = stack()
    step(model, opt, ds, 1)
    sched.step()
    exp = Experiment("rng_restart", "cpu", experiments_root=tmp_path)
    exp.dir.mkdir(); exp.ckpt_dir.mkdir()
    exp.campaign_dataset = ds
    exp.save_checkpoint(1, model, opt, sched, None, [], .2, 1, False, include_rng=True)
    expected = step(model, opt, ds, 2)
    expected_weights = {k: v.clone() for k, v in model.state_dict().items()}
    m2, o2, s2, d2 = stack()
    ck = exp.load_checkpoint("checkpoint_last.pt")
    apply_campaign_resume(ck, model=m2, opt=o2, sched=s2, scaler=None, exp=exp,
                          selection="legacy_val_dice", campaign_rng_checkpoint=True, eval_pending=False)
    restore_dataset_rng(d2, ck["dataset_rng_v1"])
    actual = step(m2, o2, d2, 2)
    assert torch.equal(expected[0], actual[0]) and torch.equal(expected[1], actual[1])
    assert expected[2:] == actual[2:]
    for key, value in m2.state_dict().items():
        assert torch.equal(value, expected_weights[key])


def test_retry_reservation_is_durable_before_spawn(tmp_path):
    attempts.save_registry(tmp_path, {"attempts": [{"n": n} for n in range(1, 5)]})
    auth = tmp_path / "reports/post_audit_training/c0_single_retry_authorization_test.json"
    auth.write_text(json.dumps({"run_id": "2026-12-02_control_pw_auto_seed42", "scope": "one_supervised_new_start_only",
                               "authorization_quote": "continue", "attempt_number": 5}))
    assert attempts.attempts_remaining(tmp_path) == 1
    n = attempts.reserve_attempt(tmp_path, command=["python", "trainer"])
    assert n == 5 and attempts.attempts_remaining(tmp_path) == 0
    attempts.update_attempt(tmp_path, n, outcome="started", wrapper_pid=123)
    with pytest.raises(RuntimeError, match="exhausted"):
        attempts.reserve_attempt(tmp_path, command=["duplicate"])
    assert len(attempts.load_registry(tmp_path)["attempts"]) == 5


def test_supervisor_never_relaxes_failed_preflight(tmp_path, monkeypatch):
    from scripts import post_audit_c0_supervisor as sup
    from ml.training.post_audit_campaign import LaunchVerdict
    monkeypatch.setattr(sup, "ROOT", tmp_path)
    monkeypatch.setattr(sup, "HOLD", tmp_path / "HOLD")
    sup.HOLD.touch()
    pf = tmp_path / sup.PREFLIGHT_PATH
    pf.parent.mkdir(parents=True)
    pf.write_text(json.dumps({"all_required_passed": False}))
    monkeypatch.setattr(sup, "validate_preflight_document", lambda *_: ["all_required_passed is not true", "gate G12 not pass"])
    monkeypatch.setattr(sup, "validate_launch", lambda *a, **k: LaunchVerdict(False, ["failed gate"]))
    allowed, reasons = sup.gates_ready(tmp_path, final_attempt=True)
    assert not allowed and "all_required_passed is not true" in reasons


def test_stale_thermal_qualification_is_rejected(tmp_path, monkeypatch):
    from ml.training import c0_thermal_qualification as q
    monkeypatch.setattr(q, "is_emergency_latched", lambda: False)
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps({"qualified_utc": (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(),
                                "attempt_n": 5, "train_entry_sha256": "abc"}))
    with pytest.raises(SystemExit, match="stale"):
        q.require_supervisor_qualification(path, expected_train_sha256="abc", expected_attempt=5)


def test_supervisor_records_child_failure_without_another_spawn(tmp_path, monkeypatch):
    import contextlib
    import sys
    from scripts import post_audit_c0_supervisor as sup
    attempts.save_registry(tmp_path, {"attempts": [{"n": n} for n in range(1, 5)]})
    auth = tmp_path / "reports/post_audit_training/c0_single_retry_authorization_test.json"
    auth.write_text(json.dumps({"run_id": sup.DEFAULT_C0_RUN_ID, "scope": "one_supervised_new_start_only",
                               "authorization_quote": "continue", "attempt_number": 5}))
    run = tmp_path / sup.RUN_ROOT / sup.DEFAULT_C0_RUN_ID
    run.mkdir(parents=True)
    monkeypatch.setattr(sup, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["supervisor", "--clean-new"])
    monkeypatch.setattr(sup, "JobLock", lambda *a: contextlib.nullcontext())
    awake = []
    monkeypatch.setattr(sup, "keep_awake", awake.append)
    monkeypatch.setattr(sup, "gates_ready", lambda *a, **k: (True, []))
    monkeypatch.setattr(sup, "trainer_pid_from_lock", lambda *a: 0)
    monkeypatch.setattr(sup, "wait_prelaunch_cool", lambda *a: 65.)
    monkeypatch.setattr(sup, "qualify_after_stable_cool", lambda *a, **k: None)
    monkeypatch.setattr(sup, "sha256_file", lambda *a: "source")
    monkeypatch.setattr(sup, "fresh_new_argv", lambda: ["trainer"])
    monkeypatch.setattr(sup, "record_open_training_session", lambda *a, **k: None)
    spawned = []
    class Child:
        pid, returncode = 12345, 1
        def poll(self): return self.returncode
    def spawn(*args):
        assert attempts.load_registry(tmp_path)["attempts"][-1]["outcome"] == "reserved"
        spawned.append(args)
        return Child()
    monkeypatch.setattr(sup, "spawn_trainer", spawn)
    assert sup.main() == 1
    assert len(spawned) == 1 and awake == [True, False]
    reg = attempts.load_registry(tmp_path)
    assert len(reg["attempts"]) == 5 and reg["attempts"][-1]["outcome"] == "failed"
    assert json.loads((run / "supervisor_state.json").read_text())["trainer_alive"] is False
