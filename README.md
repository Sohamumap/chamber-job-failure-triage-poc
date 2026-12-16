# Training job failure triage with safe auto-fixes

**An independent proof of concept for Chamber, built by Soham Umap ([Narrator Systems](https://narrator.systems)).**

> I am not affiliated with Chamber. I read your public site and launch post, worked out a problem I think you are likely to face as you grow, and built a small working answer to it. Everything here runs on made-up sample data. Nothing comes from your systems.

## What I understand you do

Chamber helps ML teams run and manage training jobs on GPU clusters, with AI that keeps jobs healthy and the cluster busy.

## The problem I think you face

Large training runs fail for a small set of reasons: out-of-memory, NCCL timeouts from one slow rank, a GPU falling off the bus, dataloader workers killed, loss going to NaN, a full checkpoint disk. Each one has a known first response, but a person still has to read the log at 3 a.m. Some fixes are safe to apply automatically and some change the training recipe, and an agent that can't tell them apart is dangerous.

## What this proof of concept does

- Matches the log tail against failure signatures for OOM, NCCL timeouts, Xid hardware faults, dataloader kills, NaN loss and full disks.
- Proposes a specific fix with a cause, a risk level and a rollback for each.
- Applies only low-risk fixes automatically (cordon a node and resume, shrink dataloader workers), and only up to two times per job before escalating.
- Routes anything that changes the recipe or deletes data (batch size, learning rate, old checkpoints) and anything unknown to a human.

## How it works

```mermaid
flowchart TD
    J[Training job fails] --> L[Read log tail]
    L --> M{Matches known signatures?}
    M -->|no| H[Page on-call with log lines]
    M -->|yes| W[Pick the highest-risk match]
    W --> F[Fix + cause + risk + rollback]
    F --> R{Risk low and fewer than 2 auto-fixes?}
    R -->|yes| A[Apply fix and resume from checkpoint]
    R -->|no| H2[Send fix to a human for approval]
```

## Architecture

```mermaid
flowchart LR
    SCHED[Cluster scheduler] -->|failed job| TRI[triage.triage]
    LOGS[(Job logs)] --> TRI
    TRI -->|auto| ACT[Resume / cordon / resize workers]
    TRI -->|human| ONC[On-call engineer]
    ACT --> SCHED
```

## Run it

Needs Python 3.10 or newer. No other packages are needed except `pytest` for the tests.

```bash
python3 demo.py          # runs the end-to-end demo on the sample data
python3 -m pytest -q     # runs the tests (4 passed)
```

## Demo output

```text
job-101.log  cuda_oom     risk=medium  -> HUMAN  halve micro-batch size and double gradient accumulation (same effective batch)
job-102.log  nccl_timeout risk=low     -> HUMAN  cordon the slow node and resume from the last checkpoint
            already auto-fixed 2 times, escalating
job-103.log  nan_loss     risk=high    -> HUMAN  resume from the checkpoint before the spike with learning rate lowered 2x
job-104.log  xid_hw       risk=low     -> AUTO   drain the node, open a hardware ticket, resume on a healthy node
job-105.log  dataloader   risk=low     -> AUTO   reduce num_workers by half and raise shm size
job-106.log  disk_full    risk=high    -> HUMAN  delete checkpoints older than the newest 3 and resume
job-107.log  unknown      risk=unknown -> HUMAN  page on-call with last 200 log lines
```

## What's in the repo

| File | What it does |
|---|---|
| `triage.py` | Failure signatures, risk policy and triage |
| `data/logs/` | Seven mock failure logs |
| `demo.py` | Triages each log and shows auto vs human |
| `tests/` | Tests for matching, escalation and worst-risk choice |

## What I inferred, and the limits

I inferred this from Chamber's public description of AI-managed training infrastructure. I don't know your scheduler or how jobs are restarted; the signatures are common PyTorch and NCCL errors, not taken from your systems.

This is a starting point, sized to show the approach in an afternoon's read, not a finished product. In a real engagement I would build it against your actual stack, data and edge cases.

## Work with me

I'm Soham Umap, founder of [Narrator Systems](https://narrator.systems). I build practical AI agents and automation, and I'd be glad to take this further with your team, whether that means hardening this idea, building something adjacent, or a written review of where your product could improve.

- Website: [narrator.systems](https://narrator.systems)
- GitHub: [@Sohamumap](https://github.com/Sohamumap)
