"""Provider selection and shared weights must not share navigation state."""
from unittest.mock import patch,MagicMock
import pytest
from .sonic_navigation import NeuralPlanner,_cuda_planner


def test_cuda_session_reused_and_serialized():
    _cuda_planner.cache_clear()
    try:
        with patch('handshake.ort_runtime.session',return_value=MagicMock()) as create:
            a=NeuralPlanner('/tmp/planner-test.onnx',device='cuda')
            b=NeuralPlanner('/tmp/planner-test.onnx',device='cuda')
            assert a.session is b.session
            assert a.run_lock is b.run_lock
            assert create.call_count==1
            a.last_ms=123
            assert b.last_ms==0
    finally:_cuda_planner.cache_clear()


def test_invalid_provider_rejected():
    with pytest.raises(ValueError):NeuralPlanner(device='invalid')


def test_seed_matches_upstream_default_and_is_per_planner(monkeypatch):
    import numpy as np
    monkeypatch.delenv('G1_PLANNER_SEED',raising=False)
    _cuda_planner.cache_clear()
    try:
        net=MagicMock();net.run.return_value=(np.zeros((1,4,36),np.float32),np.array(4))
        with patch('handshake.ort_runtime.session',return_value=net):
            a=NeuralPlanner('/tmp/seed-test.onnx',device='cuda')
            b=NeuralPlanner('/tmp/seed-test.onnx',device='cuda',seed=11)
            assert a.session is b.session and a.seed==1234 and b.seed==11
            for instance,expected in [(a,1234),(b,11)]:
                instance.generate(np.zeros((4,36)),2.8,[1,0,0],0.,3)
                assert net.run.call_args.args[1]['random_seed'].item()==expected
    finally:_cuda_planner.cache_clear()
