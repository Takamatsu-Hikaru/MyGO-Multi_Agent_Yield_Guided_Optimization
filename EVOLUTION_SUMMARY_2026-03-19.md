# MYGO Evolution Summary (through 2026-03-19)

## Why This File Exists

This note summarizes how `MYGO` has evolved across early and recent `trace.md` runs.
It is meant to record real progress that is easy to miss while debugging day by day.

The comparison here is based on representative traces including early runs under:

- `runs/20260317-142759/trace.md`
- `runs/20260317-233901/trace.md`

and later runs around:

- `runs/20260318-235300/trace.md`
- the more recent diffusion-cache literature traces discussed on 2026-03-19

## High-Level Evolution

The clearest overall pattern is:

`mock / noisy / over-broad -> real / partially controllable / increasingly evidence-grounded`

This is not yet a finished autonomous research system, but it is no longer an empty shell or a prompt toy.
The workflow is visibly becoming more structured, more grounded, and more controllable.

## Stage 1: Earliest State

In the earliest traces, several limitations were obvious.

### 1. Mock mode and environment fragility

Early traces showed runs executing in `mock` mode.
This meant the system could produce a full-looking trace without actually grounding itself in real literature.

This mattered because:

- retrieval quality was not being tested for real
- downstream idea quality looked better than it actually was
- the pipeline could appear healthy while avoiding the hardest part of the problem

### 2. Retrieval and topic control were weak

The early system could drift badly.
Even when the user intended to talk about `diffusion cache`, the pipeline could broaden or reinterpret the problem too loosely.

This led to issues like:

- generic caching papers
- benchmark-overfitting style papers unrelated to the intended domain
- weak coupling between question scope and query scope

### 3. The workflow felt more like a linear demonstration than a research process

The early pipeline was closer to:

- ask question
- retrieve something
- extract something
- score some ideas
- pick a hypothesis
- write an experiment plan

This gave useful structure, but it still felt too straight-line and too willing to proceed on weak evidence.

### 4. Prompt and output stability problems were visible

The early traces and worklogs showed that several parts of the system still had unstable output contracts, including:

- mock-heavy fallback behavior
- schema coercion issues
- extraction formatting issues
- more brittle agent outputs

### 5. Trace readability itself was rough

Some early trace files show visible encoding problems and rough presentation quality.
That matters more than it sounds, because if the trace is hard to read, the workflow becomes harder to debug and harder to trust.

## Stage 2: Intermediate State

By the middle stage, the system had stopped being merely a prompt pipeline and started becoming an evidence-bound scouting workflow.

### 1. Real retrieval became part of the core loop

The system began running against a real provider and real paper sources instead of only mock scaffolds.
This surfaced real issues such as:

- Semantic Scholar rate limits
- source inconsistency
- topic drift
- noisy evidence pools

This was painful, but it was the correct failure mode to hit.

### 2. Query rewrite became a real control point

Instead of assuming the model would naturally preserve the intended topic, the workflow started treating question phrasing and query rewriting as a critical stage.

That changed the system from:

- loose semantic expansion

to:

- constrained retrieval intent shaping

This was one of the biggest real improvements.

### 3. Specialist roles became more meaningful

The multi-agent layer stopped being just decorative role names and became more functionally differentiated.

The intended roles became clearer:

- `sota`: is the idea actually strong, or is it trick-SOTA-like?
- `benchmark`: is the evaluation protocol structurally weak or unfair?
- `missing_spot`: what is everyone overlooking?
- `protocol`: what is needed to turn the idea into a minimal experiment?

This made the workflow more like research critique and less like role-play.

### 4. Experiment bridging started to exist

The project began to produce:

- isolated workspaces
- backend request manifests
- SSH runner scaffolds
- experiment plans under `lab/`

Even though this was not yet a true automated experiment loop, it meant the project was no longer just generating text.

## Stage 3: Current State (2026-03-19)

The current system is clearly better than the earliest traces.
The improvement is not abstract; it is visible in the workflow behavior.

### 1. Literature quality is now partially controllable

The biggest shift is that retrieval is no longer simply accepted.
Now the pipeline can stop and force human review before extraction.

That means the system finally acknowledges a core research reality:

- bad evidence in
- bad ideas out

This is a real maturation step.

### 2. The question prompt now strongly affects retrieval quality in a productive way

Recent diffusion-cache traces show that once the question became more specific, the paper pool improved substantially.

Instead of mostly irrelevant or generic cache papers, the system started recovering a genuine method line around:

- TeaCache
- TaylorSeer
- FISEdit
- Smooth Cache
- DiCache
- ClusCa
- related adaptive or sparse caching work

This is a major step up from earlier traces.

### 3. The workflow now has meaningful human checkpoints

The system now includes actual gating behavior around:

- literature curation
- idea curation
- final human approval

This matters because earlier versions still behaved too much like a pipeline that wanted to keep moving even when the evidence quality did not justify it.

### 4. The idea layer is moving toward rebuttal-driven refinement

The current design intent is no longer just:

- generate ideas
- score them
- pick one

It is moving toward:

- generate candidate ideas
- let specialists challenge them
- revise them
- loop before hypothesis compression

This is still incomplete, but the direction is much closer to the intended research process.

### 5. Code context has started to become a real workflow stage

A new `repo_context` stage now exists in the pipeline.
This is important because earlier versions mainly treated repos as a late binding concern.

Now the system can at least begin to ask:

- which local repo fits which idea?
- where are the likely entrypoints?
- what are the candidate patch sites?
- which idea has the highest implementation leverage?

This is the beginning of a code-aware workflow instead of a paper-only workflow.

## What Has Clearly Improved

Looking across the traces, the following improvements are real and defensible.

### 1. Better grounding

The system has moved from mock-heavy or loosely grounded behavior to real literature interaction and explicit evidence curation.

### 2. Better control

The user now has more practical control over:

- paper inclusion/exclusion
- pinning core evidence
- deciding whether the workflow should proceed
- eventually injecting repo context

### 3. Better decomposition

The workflow is now better separated into:

- retrieval
- evidence curation
- extraction
- idea generation
- specialist rebuttal
- repo fit
- readiness
- experiment bridge

### 4. Better alignment with actual research practice

The system now behaves more like:

- gather evidence
- challenge evidence
- refine direction
- then consider execution

instead of pretending that one clean chain can go from vague question to experiment plan without friction.

## What Still Has Not Fully Evolved Yet

This progress is real, but the project is still transitional.

### 1. The backbone is still mostly linear

Even now, the main workflow is best described as:

- linear backbone
- plus local loops and checkpoints

It is not yet a true graph-style research workflow with rich backtracking.

### 2. Retrieval still needs better domain separation

Recent traces still show issues such as:

- diffusion LLM papers mixed into image/video diffusion core sets
- a few false positives still entering domain core
- inspiration pools still being too permissive

### 3. Repo context is still lightweight

The new code-aware stage can scan and summarize, but it does not yet strongly influence:

- hypothesis ranking
- readiness
- concrete patch planning
- code-writing behavior

### 4. Long-term memory is not the current win condition

The system does not yet have a strong:

- experience bank
- tool-use memory
- cross-run learning memory
- stateful research memory graph

But this is acceptable for now, because the current priority is to stabilize the backbone.

## Most Important Takeaway

If someone only looked at today's bugs, they could conclude that the project is still messy.
That would be incomplete.

If someone compares the early traces with the current ones, the stronger conclusion is:

`MYGO is evolving from a rough research-pipeline prototype into a genuinely usable evidence-bound scouting system.`

The project still has unresolved problems.
But the direction is not random anymore.
The traces now show:

- more grounded retrieval
- more useful human intervention
- more realistic research flow control
- better specialist role alignment
- an emerging bridge from ideas to code reality

## Reflection

This progress matters especially because this is the first project being pushed in this style.
That context should not be ignored.

The system did not start at its current level because the correct design had to be discovered through:

- real runs
- real retrieval failures
- real trace inspection
- repeated workflow clarification

That is visible in the traces themselves.
The traces are not just logs of failure; they are evidence of system evolution.
