"""Training job failure triage.

Reads the tail of a failed GPU training job's log, matches it against known failure
signatures, and proposes a fix with a risk level and a rollback. Low-risk fixes (resume
from checkpoint, retry on a fresh node) can be applied automatically; anything that
changes the training recipe is routed to a human."""
import re

RULES = [
    {"id": "cuda_oom", "pattern": r"CUDA out of memory|torch\.OutOfMemoryError",
     "cause": "GPU ran out of memory", "fix": "halve micro-batch size and double gradient accumulation (same effective batch)",
     "risk": "medium", "rollback": "restore original micro-batch and accumulation"},
    {"id": "nccl_timeout", "pattern": r"NCCL.*tim(e|ing) ?out|Watchdog caught collective operation timeout",
     "cause": "a collective op timed out, usually one slow or dead rank", "fix": "cordon the slow node and resume from the last checkpoint",
     "risk": "low", "rollback": "uncordon node"},
    {"id": "xid_hw", "pattern": r"Xid (79|48|63|64)|GPU has fallen off the bus|uncorrectable ECC",
     "cause": "GPU hardware fault", "fix": "drain the node, open a hardware ticket, resume on a healthy node",
     "risk": "low", "rollback": "none needed"},
    {"id": "dataloader", "pattern": r"DataLoader worker \(pid \d+\) is killed|Bus error|shm",
     "cause": "dataloader workers killed, usually /dev/shm too small or host RAM pressure", "fix": "reduce num_workers by half and raise shm size",
     "risk": "low", "rollback": "restore num_workers"},
    {"id": "nan_loss", "pattern": r"loss[ =:]+nan|Loss is NaN|non-finite loss",
     "cause": "loss diverged to NaN", "fix": "resume from the checkpoint before the spike with learning rate lowered 2x",
     "risk": "high", "rollback": "resume original run config"},
    {"id": "disk_full", "pattern": r"No space left on device",
     "cause": "checkpoint volume full", "fix": "delete checkpoints older than the newest 3 and resume",
     "risk": "high", "rollback": "none: deleted checkpoints are gone"},
]
AUTO_RISK = {"low"}


def triage(log_text, attempts=0, max_auto=2):
    hits = [r for r in RULES if re.search(r["pattern"], log_text, re.I)]
    if not hits:
        return {"id": "unknown", "cause": "no known signature", "fix": "page on-call with last 200 log lines",
                "risk": "unknown", "action": "human"}
    order = {"high": 0, "medium": 1, "low": 2}
    r = dict(sorted(hits, key=lambda h: order[h["risk"]])[0])  # worst risk wins
    r.pop("pattern")
    if r["risk"] in AUTO_RISK and attempts < max_auto:
        r["action"] = "auto"
    else:
        r["action"] = "human"
        if r["risk"] in AUTO_RISK:
            r["note"] = f"already auto-fixed {attempts} times, escalating"
    r["also_seen"] = [h["id"] for h in hits if h["id"] != r["id"]]
    return r
