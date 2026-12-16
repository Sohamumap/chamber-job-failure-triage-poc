from triage import triage

def test_oom_needs_human():
    r = triage("torch.OutOfMemoryError: CUDA out of memory")
    assert r["id"] == "cuda_oom" and r["action"] == "human"

def test_nccl_auto_then_escalate():
    log = "Watchdog caught collective operation timeout NCCL"
    log = "NCCL Watchdog caught collective operation timeout"
    assert triage(log)["action"] == "auto"
    assert triage(log, attempts=2)["action"] == "human"

def test_worst_risk_wins():
    r = triage("loss nan\nDataLoader worker (pid 1) is killed")
    assert r["id"] == "nan_loss" and "dataloader" in r["also_seen"]

def test_unknown():
    assert triage("Segmentation fault")["action"] == "human"
