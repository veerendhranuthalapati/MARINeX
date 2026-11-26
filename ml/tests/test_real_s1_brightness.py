import numpy as np
import pytest
from ml.data.real.dataset import RealS1Dataset


def test_brightness_preserves_labels_cache_channels_and_crop_rng():
    original = RealS1Dataset([], ["TRAIN"], augment=True, seed=42)
    shifted = RealS1Dataset([], ["TRAIN"], augment=True, seed=42, brightness_db=3)
    repeat = RealS1Dataset([], ["TRAIN"], augment=True, seed=42, brightness_db=3)
    image = np.arange(128, dtype=np.float32).reshape(8, 8, 2) / 10 - 30
    mask = np.eye(8, dtype=np.uint8)
    saved = image.copy()
    for _ in range(5):
        a, am = original._augment(image, mask)
        b, bm = shifted._augment(image, mask)
        c, cm = repeat._augment(image, mask)
        assert np.array_equal(am, bm) and np.array_equal(bm, cm)
        assert np.array_equal(b, c)
        assert np.max(abs(b-a)) <= 3.00001
        assert np.ptp(b-a) < 1e-5
        assert np.array_equal(image, saved)
        assert original.rng.rand() == shifted.rng.rand() == repeat.rng.rand()


@pytest.mark.parametrize('splits,augment,amplitude', [(['VAL'],True,3),(['TRAIN','VAL'],True,3),(['TRAIN'],False,3),(['TRAIN'],True,-1),(['TRAIN'],True,float('nan')),(['TRAIN'],True,4)])
def test_brightness_rejects_invalid_scope_and_amplitude(splits,augment,amplitude):
    with pytest.raises(ValueError):
        RealS1Dataset([],splits,augment=augment,brightness_db=amplitude)
