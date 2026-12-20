from ml.training.research.lr_finder import LRFinderConfig, log_lr_schedule


def test_log_lr_schedule_endpoints():
    cfg = LRFinderConfig(lr_min=1e-5, lr_max=1e-1, num_steps=5)
    sched = log_lr_schedule(cfg)
    assert len(sched) == 5
    assert abs(sched[0] - 1e-5) / 1e-5 < 1e-3
    assert abs(sched[-1] - 1e-1) / 1e-1 < 1e-3
    assert sched[1] > sched[0]