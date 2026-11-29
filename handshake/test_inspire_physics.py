import numpy as np
from .sonic_tracker import SonicTracker
from .physical_live import ReferenceBuffer


def test_named_body_mapping_and_dynamic_fingers_have_no_simulator_warnings():
    tracker=SonicTracker(inspire=True)
    assert tracker.model.nq==60 and tracker.model.nu==53
    assert len(tracker.body_q)==29 and len(set(tracker.body_a))==29
    # Right arm addresses move when 12 left finger joints are inserted.
    assert not np.array_equal(tracker.body_q,np.arange(7,36))
    q=np.r_[[0,0,.78,1,0,0,0],tracker.default]
    tracker.reset(q)
    np.testing.assert_allclose(tracker.data.qpos[tracker.body_q],tracker.default)
    reference=ReferenceBuffer();reference.add(0,q);reference.add(10,q)
    for t in np.arange(0,3,.02):
        tracker.set_fingers(np.full(24,.4));tracker.step(reference,float(t))
    assert np.isfinite(tracker.data.qpos).all()
    assert not tracker.fallen
    assert not tracker.data.warning.number.any()
    assert tracker.data.time>2.99
