from types import SimpleNamespace
import sys

import pytest
from .npc_cloud import Budget
from .npc_live_smoke import run_smoke, settle_live


def test_live_final_seconds_are_settled_once_and_unknown_usage_is_retained(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite')
    call=budget.reserve()
    assert settle_live(budget,call,12.) == .01
    assert settle_live(budget,call,20.) == .01
    next_call=budget.reserve()
    with pytest.raises(ValueError):
        settle_live(budget,next_call,float('nan'))
    assert budget.summary()['unknown_calls']==1
    with pytest.raises(ValueError):
        budget.reserve()


def test_http_upgrade_rejection_creates_no_paid_session_or_unknown_reservation(tmp_path,monkeypatch):
    class Rejected(Exception):
        status_code=403
        resp_body='{"error":{"code":"invalid_origin","type":"invalid_request_error"}}'
    def reject(*args,**kwargs):
        assert kwargs['suppress_origin'] is True
        raise Rejected()
    monkeypatch.setitem(sys.modules,'websocket',SimpleNamespace(enableTrace=lambda enabled:None,create_connection=reject))
    budget=Budget(tmp_path/'budget.sqlite')
    report,audio=run_smoke('test-private-key',budget,b'')
    assert report['http_status']==403 and report['api_error_code']=='invalid_origin'
    assert not report['session_started'] and not audio
    assert budget.summary()['unknown_calls']==0
    assert budget.summary()['reserved_or_spent_usd']==0


def test_uncertain_transport_failure_never_refunds_the_reservation(tmp_path,monkeypatch):
    def timeout(*args,**kwargs):raise TimeoutError()
    monkeypatch.setitem(sys.modules,'websocket',SimpleNamespace(enableTrace=lambda enabled:None,create_connection=timeout))
    budget=Budget(tmp_path/'budget.sqlite')
    report,_=run_smoke('test-private-key',budget,b'')
    assert report['status']=='FAIL'
    assert report['budget']['unknown_calls']==1
