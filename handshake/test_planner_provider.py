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
