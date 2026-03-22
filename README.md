# MYGO

迷子でも進め。

`MYGO` (Multi-Agent Yield-Guided Optimization) is a repo-bound optimizer rebuilt from `MYGOV4`.

It exists because `MYGOV4` was good at literature scouting, critique, benchmark skepticism, and hypothesis compression, but that behavior is not the right default when the real goal is:

- read a target repository
- import a small number of useful mechanisms from papers
- patch the code
- run short experiments
- keep memory of what worked
- iterate toward a better implementation

For diffusion cache acceleration work, especially against a concrete repository such as `TaylorSeer`, that shift is large enough that a light prompt change is not enough. The workflow, artifacts, memory model, and execution layer all need to change. `MYGOV5` is that refactor.

## Why `MYGOV4` Was Not Enough

`MYGOV4` was designed as a research scout and review system. It was strong at:

- constrained retrieval
- paper triage
- benchmark and fairness critique
- idea debate
- protocol readiness checks
- stopping weak ideas before experiments

That is useful, but it naturally pushes the system toward:

- meta-analysis
- benchmark repair
- rebuttal-style reasoning
- review-heavy loops
- "should we do this?" instead of "what do we patch next?"

That behavior is correct for a scout. It is wrong for a repo-bound optimizer.

For the `TaylorSeer`-style use case, the actual target is narrower and more operational:

- identify acceleration touchpoints in code
- bind literature mechanisms to real files and functions
- synthesize a small patch
- run a short validation loop
- escalate survivors to heavier runs
- accumulate structured experience across runs

That required a substantial redesign rather than another layer of prompt steering.

## What Was Rebuilt

`MYGOV5` keeps the useful base from `MYGOV4`:

- retrieval
- structured extraction
- checkpointing
- run artifact management
- experiment packaging skeleton

But the system was reoriented around execution and iteration.

### 1. Workflow Reorientation

The center of gravity moved from:

`retrieval -> critique -> debate -> readiness`

to:

`memory -> papers -> repo scan -> ToT -> patch candidate -> patch execution -> short eval -> survivor -> result ingestion -> memory`

This is the main architectural change.

### 2. Memory-First Design

`MYGOV4` mostly reasoned per run. `MYGOV5` adds structured memory and uses it before ideation.

Current memory layers:

- `repo_memory`
- `mechanism_memory`
- `experiment_memory`
- `reflection_memory`
- `heuristic_memory`
- `run_history`

The goal is not to keep chat logs. The goal is to store reusable optimization experience in a form that can affect future ranking and decisions.

### 3. Repo-Aware Analysis

`MYGOV5` is expected to read a target repository and bind ideas to code.

It now scans local repos, extracts:

- entrypoints
- candidate patch sites
- cache-related modules
- metric hints
- execution hints

and feeds those into idea and patch ranking.

For the current workflow, `TaylorSeer` is the main reference target.

### 4. ToT + Reflection Artifacts

`MYGOV5` keeps explicit reasoning artifacts instead of letting reasoning disappear into a single trace.

Important artifacts include:

- `tot_reflection.json`
- `patch_candidates.json`
- `survivor_selection.json`
- `evolution_summary.json`

This is part of the self-evolution loop. The system should not only decide. It should remember why it decided.

### 5. Patch-Oriented Loop

`MYGOV4` stopped mostly at hypotheses and plans. `MYGOV5` pushes further into execution.

Current execution-side artifacts include:

- `patch_execution.json`
- `short_eval_results.json`
- `survivors_after_short_eval.json`
- `experiment_report.json`
- `baseline_vs_modified.json`

The system already supports minimal real edits in experiment worktrees and short validation checks.

### 6. Local Repository Binding

`MYGOV5` was extended to bind local repositories directly instead of always falling back to generic placeholders.

For `TaylorSeer`, the current system can:

- detect local repo binding
- package the repo into a worktree
- reuse existing sample/eval script hints
- build local baseline / modified / eval wrappers

### 7. Quality Evaluation Integration

For diffusion cache work, quality retention matters as much as speed. `MYGOV5` now supports ingestion of a lightweight image-quality bundle:

- `PSNR`
- `SSIM`
- `LPIPS`

This is wired into experiment result ingestion and summary artifacts.

### 8. SSH / AutoDL Skeleton

`MYGOV5` now generates SSH-oriented remote execution bundles:

- sync
- prepare
- baseline
- modified
- eval
- status
- fetch

and emits helper scripts plus password-env-aware command variants for AutoDL-style remote execution.

This is not yet a fully autonomous remote runner, but it is no longer just a placeholder.

## Current Workflow

The intended operating loop is:

1. Load memory
2. Retrieve a narrow mechanism set
3. Read the target repo
4. Generate ToT-style mechanism ideas
5. Write reflection artifacts
6. Select patch candidates
7. Create an experiment workspace
8. Apply a minimal or semantic patch
9. Run short evaluation
10. Select survivors
11. Run heavier local or remote experiments
12. Ingest results
13. Write memory back
14. Iterate

This is the core `MYGOV5` identity.

## What `MYGOV5` Can Do Now

Current working capabilities:

- load and write structured memory
- run repo-aware literature-to-code ideation
- analyze local `TaylorSeer` source code
- bind experiment workspaces to the local repo
- generate patch candidates
- apply minimal real edits to worktree copies
- apply template-based semantic patches to selected Python files
- run a local staged execution skeleton:
  - `prepare`
  - `baseline`
  - `modified`
  - `eval`
- ingest quality metrics from generated reports
- build SSH/AutoDL execution bundles
- run SSH stage dry-runs with structured artifacts
- validate a real `TaylorSeer-FLUX` smoke generation on a cloned remote machine with local model assets and a Blackwell-compatible PyTorch environment

## What Is Still Incomplete

This is not finished. The current limitations are real.

### 1. Not Yet a Fully Autonomous Experiment Loop

The local execution chain exists, but full end-to-end execution is still environment-sensitive and not yet robust enough to call "hands-off".

### 2. Patch Executor Is Still Narrow

The system can do minimal real edits and a small number of template-based semantic patches, but it does not yet perform broad, reliable mechanism-level code synthesis.

### 3. AutoDL Is Prepared, Not Fully Closed

The SSH / AutoDL layer has requests, commands, helper scripts, and stage execution scaffolding, but not a full submit/poll/fetch/reconcile controller with stable remote-state handling.

### 4. Efficiency Metrics Need To Be Elevated

Quality metrics are wired in. Timing is partially tracked. But real speedup, wall-clock comparison, and GPU-time-aware reporting still need to become first-class outputs.

### 5. Some `MYGOV4` Scout Residue Still Exists

The direction has changed, but some artifacts, naming, and review-oriented phrasing still carry `MYGOV4` assumptions.

### 6. Encoding Cleanup Is Still Needed

Some trace and JSON outputs still show encoding issues. This is mostly a usability and artifact-quality problem, but it matters for reflection and memory quality.

## Relationship Between `MYGOV4` and `MYGOV5`

`MYGOV4` should not be treated as garbage. It solved a different problem.

The clean split is:

- `MYGOV4`: research scout, evidence gate, audit layer
- `MYGOV5`: repo-bound optimizer, patch loop, execution layer

That separation is intentional.

`MYGOV5` should generate and test patchable ideas.
`MYGOV4`, if reintroduced later, should act as an outer audit layer rather than competing with `MYGOV5` on idea generation.

## Current Objective

The current objective is to make `MYGOV5` a practical optimization loop for diffusion cache acceleration repositories, with `TaylorSeer` as the first serious target.

That means pushing the system toward:

- mechanism-level patching
- real baseline vs modified runs
- remote AutoDL execution
- stronger result comparison
- cleaner memory-driven iteration

## Quick Start

```bash
cd mygov5
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Mock optimizer run:

```bash
mygo run --mock --optimizer-fastpath --question "Analyze TaylorSeer repo for cache-based diffusion acceleration opportunities and bind candidate mechanisms to code touchpoints" --repo-root "D:\python\gpugpugpu\TaylorSeer"
```

Manual-only optimizer run (no retrieval, only `manual_papers` + local repo):

```bash
mygo run --mode manual_only --optimizer-fastpath --question "Read provided diffusion-cache papers and patch TaylorSeer for acceleration" --repo-root "D:\python\gpugpugpu\TaylorSeer"
```

In `manual_only` mode:

- retrieval query generation and retrieval are skipped
- literature comes from `manual_papers` plus your checkpoint curation
- validator hard-abort is downgraded to a human review checkpoint
- readiness hard-stop is disabled; final go/no-go is decided at `human_checkpoint`

Optional one-shot seeding of built-in diffusion cache references:

```bash
mygo seed-manual-papers --profile diffusion_cache_taylorseer
```

This profile writes `taylorseer`, `dicache`, `teacache`, and `deepcache` markdown files into `manual_papers/domain_core`.

Local staged execution:

```bash
mygo local-run --run-dir D:\python\gpugpugpu\runs\<RUN_ID> --stage all --dry-run --json
```

SSH staged execution:

```bash
mygo ssh-run --request D:\python\gpugpugpu\lab\worktrees\<EXPERIMENT_ID>\ssh_remote_request.json --stage all --dry-run --json
```

Separate remote FLUX frontend:

```bash
set PYTHONPATH=D:\python\gpugpugpu\mygov5\src
set REMOTE_FLUX_PASSWORD=your_password
mygo-remote-flux-ui --host connect.westd.seetacloud.com --port 31050 --user root --conda-env FLUX_BW
```

Then open `http://127.0.0.1:8765`.

This frontend is intentionally separate from the MYGOV5 main UI. It is a lightweight control panel for:

- setting prompt / steps / width / height / seed / model
- launching one remote `TaylorSeer-FLUX` generation job
- pulling the generated image back to local `lab/reports/...`
- showing wall-clock runtime in the page
- optionally computing `PSNR`, `SSIM`, and `LPIPS` if a remote reference image folder is provided

Main MYGOV5 frontend can now drive the same remote FLUX closure indirectly, as long as the remote env is configured before launch:

```bash
set PYTHONPATH=D:\python\gpugpugpu\mygov5\src
set REMOTE_FLUX_PASSWORD=your_password
set RESEARCH_SCOUT_FLUX_REMOTE_HOST=connect.westd.seetacloud.com
set RESEARCH_SCOUT_FLUX_REMOTE_PORT=31050
set RESEARCH_SCOUT_FLUX_REMOTE_USER=root
set RESEARCH_SCOUT_FLUX_REMOTE_PASSWORD_ENV=REMOTE_FLUX_PASSWORD
set RESEARCH_SCOUT_FLUX_REMOTE_CONDA_ENV=FLUX_BW
set RESEARCH_SCOUT_FLUX_REMOTE_BASELINE_REPO_ROOT=/root/TaylorSeer-FLUX
set RESEARCH_SCOUT_FLUX_REMOTE_WORK_ROOT=/root/autodl-tmp/mygov5_remote_flux
set RESEARCH_SCOUT_FLUX_STEPS=1
set RESEARCH_SCOUT_FLUX_WIDTH=512
set RESEARCH_SCOUT_FLUX_HEIGHT=512
python -m research_scout.frontend_server
```

If you want the same setup without manually typing every environment variable, use:

```powershell
.\start_flux_closure_ui.ps1 -RemotePassword 'your_password' -SkipFlopsEval
```

Then open `http://127.0.0.1:8765`, fill the question, point `repo-path` at your local `TaylorSeer-FLUX`, enable `optimizer-fastpath`, and start the run.

In the main frontend:

- fill the question
- set the local TaylorSeer path in `repo-path`, or choose an uploaded repo
- enable `optimizer-fastpath` if you want the run to continue through checkpoints automatically
- start the run and watch the result cards in the same UI

Remote FLUX experiment closure:

```bash
set PYTHONPATH=D:\python\gpugpugpu\mygov5\src
set REMOTE_FLUX_PASSWORD=your_password
python -m research_scout.cli remote-flux-suite --prompt "A red colored car." --steps 1 --width 512 --height 512 --skip-flops-eval
```

To write the fetched results back into an existing MYGOV5 `run_dir`:

```bash
python -m research_scout.cli remote-flux-suite --prompt "A red colored car." --steps 1 --skip-flops-eval --adopt-run-dir D:\python\gpugpugpu\runs\20260320-153517
```

This suite does the following in one run:

- syncs the local `TaylorSeer-FLUX` repo to a fresh remote work directory
- runs a remote baseline from the known-good remote repo
- runs a remote modified candidate from the synced local repo
- runs remote `PSNR`, `SSIM`, and `LPIPS` evaluation against baseline outputs
- fetches images and writes local `experiment_report.json`, `baseline_vs_modified.json`, and `result_ingestion.json`
- optionally mirrors those artifacts into an existing MYGOV5 `run_dir` plus its `experiment_workspace.reports_dir`

The main optimizer pipeline can also auto-call this suite when all of the following are true:

- the selected repo binds to `TaylorSeer-FLUX`
- `RESEARCH_SCOUT_FLUX_REMOTE_HOST` is configured
- the SSH password env referenced by `RESEARCH_SCOUT_FLUX_REMOTE_PASSWORD_ENV` is available
- the run reaches experiment execution, either by manual checkpoint approval or `--optimizer-fastpath`

If you prefer not to type the Python command, use:

```powershell
.\run_remote_flux_suite.ps1 -Prompt "A red colored car." -Steps 1 -SkipFlopsEval
```

## Directory Layout

- `src/research_scout/`: pipeline, agents, execution, memory, repo binding
- `memory/`: structured persistent memory store
- `lab/`: experiment workspaces, patches, reports, run assets
- `runs/`: top-level run artifacts
- `tests/`: local tests

## Summary

`MYGOV5` is a deliberate refactor of `MYGOV4`, not a minor variant.

The reason is simple:

`MYGOV4` was optimized to judge ideas.
`MYGOV5` is being optimized to patch repositories, run experiments, remember outcomes, and evolve.
