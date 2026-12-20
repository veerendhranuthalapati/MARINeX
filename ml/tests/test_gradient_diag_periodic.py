from ml.training.research.gradient_diag import GradientDiagConfig, maybe_record_gradient_diag
from ml.models.unet import UNetBaseline


def test_gradient_diag_not_every_step():
    m = UNetBaseline(in_channels=2, num_classes=1, base_features=4)
    cfg = GradientDiagConfig(every_n_optimizer_steps=50)
    assert maybe_record_gradient_diag(m, 49, cfg) is None
    snap = maybe_record_gradient_diag(m, 50, cfg)
    assert snap is not None
    assert snap.global_step == 50