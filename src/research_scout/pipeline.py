from __future__ import annotations

import json
import hashlib
import fnmatch
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import difflib

from research_scout.agents.base import AgentContext
from research_scout.agents.benchmark import BenchmarkAgent
from research_scout.agents.critic import CriticAgent
from research_scout.agents.debate import DebateAgent
from research_scout.agents.flux_interface import FluxInterfaceAgent, FluxInterfaceContext
from research_scout.agents.idea import IdeaAgent
from research_scout.agents.missing_spot import MissingSpotAgent
from research_scout.agents.protocol import ProtocolAgent
from research_scout.agents.sota import SotaAgent
from research_scout.checkpoint import read_checkpoint, write_checkpoint
from research_scout.config import AppConfig
from research_scout.experiment import (
    execute_patch_plan,
    ingest_experiment_results,
    initialize_backend_request,
    initialize_experiment_report,
    initialize_ssh_remote_request,
    plan_experiment,
    run_short_eval,
    select_survivor_after_short_eval,
    setup_experiment_workspace,
    validate_experiment_workspace,
)
from research_scout.extraction import extract_records
from research_scout.hypothesis import build_hypotheses
from research_scout.interactive_checkpoint import run_idea_checkpoint_dialog, run_literature_checkpoint_dialog, run_validator_checkpoint_dialog
from research_scout.idea_loop import run_idea_loop
from research_scout.llm import LLMClient
from research_scout.manual_papers import bootstrap_manual_papers, load_manual_papers, manual_payload_to_raw_paper
from research_scout.memory import build_memory_context, build_memory_writeback_report, load_memory_store, save_memory_store, update_memory_store
from research_scout.paper_policy import is_synthesis_eligible, screen_raw_paper
from research_scout.remote_flux_experiment import run_remote_flux_experiment
from research_scout.validator import decide_validator_gate, validate_literature_state
from research_scout.models import (
    Assessment,
    CandidateHypothesis,
    CandidateIdea,
    Critique,
    ExperimentBackendRequest,
    ExperimentReport,
    ExperimentValidation,
    ExperimentWorkspace,
    FluxExperimentRequest,
    HumanCheckpoint,
    ValidationCheckpoint,
    IdeaCheckpoint,
    LiteratureCheckpoint,
    PaperRecord,
    RawPaper,
    ReadinessDecision,
    RepoContext,
    RepoContextRequest,
    ResultIngestion,
    SSHRemoteRequest,
    StageContract,
    to_plain_dict,
)
from research_scout.planner import build_query_plan, generate_search_queries
from research_scout.readiness import evaluate_readiness
from research_scout.repo_binding import bind_repo
from research_scout.repo_context import build_repo_context
from research_scout.retrieval import retrieve_papers
from research_scout.trace import TraceRecorder
from research_scout.utils import ensure_dir, read_json, write_json


STAGE_CONTRACTS = [
    StageContract("memory_load", [], ["memory_context.json"], "structured optimizer memory was loaded", "MYGO_E00"),
    StageContract("query_rewrite", [], ["query_plan.json", "search_queries.json"], "high-precision retrieval queries prepared", "MYGO_E01"),
    StageContract("retrieval", ["search_queries.json"], ["domain_core_papers.json", "paper_records.json", "retrieval_diagnostics.json"], "clean mechanism-oriented paper set is available", "MYGO_E02"),
    StageContract("literature_checkpoint", ["domain_core_papers.json", "cross_domain_inspiration_papers.json"], ["literature_checkpoint.json", "curated_domain_core_papers.json", "curated_cross_domain_inspiration_papers.json"], "operator confirms the paper set is clean enough for optimizer ideation", "MYGO_E02A"),
    StageContract("idea_expansion", ["paper_records.json"], ["candidate_ideas.json"], "implementation-oriented optimizer ideas are available", "MYGO_E03"),
    StageContract("specialist_review", ["candidate_ideas.json"], ["idea_round_1.json"], "idea tradeoffs, implementation risks, and patchability were reviewed", "MYGO_E04"),
    StageContract("idea_checkpoint", ["idea_round_1.json", "specialist_assessments.json"], ["idea_checkpoint.json", "curated_candidate_ideas.json"], "operator selected the optimizer directions worth carrying forward", "MYGO_E04A"),
    StageContract("repo_context", ["curated_candidate_ideas.json"], ["repo_context_request.json", "repo_context.json"], "candidate ideas are bound to concrete repo touchpoints", "MYGO_E04B"),
    StageContract("hypothesis_selection", ["curated_candidate_ideas.json", "repo_context.json"], ["patch_candidates.json", "survivor_selection.json", "candidate_hypotheses.json", "critique.json", "readiness.json", "repo_binding.json"], "surviving directions are compressed into executable optimization hypotheses", "MYGO_E05"),
    StageContract("human_checkpoint", ["critique.json", "readiness.json"], ["human_checkpoint.json"], "operator approves which optimizer hypothesis can enter experiment planning", "MYGO_E05A"),
    StageContract("experiment_planning", ["candidate_hypotheses.json"], ["experiment_plan.json"], "experiment patch plan is available", "MYGO_E06"),
    StageContract("experiment_validation", ["experiment_plan.json", "experiment_workspace.json"], ["experiment_validation.json"], "workspace and patch plan are valid", "MYGO_E07"),
    StageContract("result_ingestion", ["experiment_report.json"], ["result_ingestion.json"], "results were written back into the optimizer run", "MYGO_E08"),
    StageContract("memory_writeback", ["result_ingestion.json"], ["memory_writeback.json"], "structured optimizer memory was updated", "MYGO_E09"),
]


def run_pipeline(
    question: str,
    config: AppConfig,
    *,
    mode: str = "mixed",
    resume: bool = False,
    run_dir: Path | None = None,
    repo_root: Path | None = None,
    repo_hints: list[str] | None = None,
    interactive_checkpoints: bool = False,
    optimizer_fastpath: bool = False,
) -> Path:
    if resume and run_dir is None:
        raise ValueError("resume requires run_dir")

    if run_dir is None:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = ensure_dir(config.runtime.output_root / run_id)
    else:
        run_dir = ensure_dir(run_dir)

    project_root = Path(__file__).resolve().parents[2]
    memory_store_path, memory_store = load_memory_store(project_root)
    repo_id = _derive_repo_id(repo_root, question)
    memory_context = build_memory_context(memory_store, repo_id=repo_id, question=question)

    trace = TraceRecorder(run_dir)
    llm = LLMClient(config.llm)
    manual_only_mode = mode.strip().lower() == "manual_only"
    checkpoint = read_checkpoint(run_dir) if resume else None
    if checkpoint and not question:
        question = str(checkpoint.get("question", ""))

    repo_request_path = run_dir / "repo_context_request.json"
    if repo_root is None and repo_request_path.exists():
        payload = _load_json(repo_request_path)
        if isinstance(payload, dict) and str(payload.get("repo_root", "")).strip():
            repo_root = Path(str(payload.get("repo_root")))
            repo_hints = list(payload.get("user_hints", [])) if isinstance(payload.get("user_hints", []), list) else repo_hints

    trace.heading("MYGOV5 Input")
    trace.text("系统名称", "MYGOV5 - Repo-bound Optimizer for Diffusion Acceleration")
    trace.text("问题", question)
    trace.text("运行模式", mode)
    trace.text("LLM 模式", "mock" if llm.mock else (config.llm.model or "provider-default"))
    if manual_only_mode:
        trace.text("文献来源", "manual_only: skip retrieval, use manual_papers + repo context")
    if checkpoint:
        trace.text("Resume checkpoint", str(checkpoint.get("last_completed_stage", "unknown")))
    trace.heading("Memory")
    trace.text("Repo id", repo_id)
    trace.json_block("Memory context", memory_context)
    write_json(run_dir / "stage_contracts.json", STAGE_CONTRACTS)
    write_json(run_dir / "memory_context.json", memory_context)
    write_json(run_dir / "memory_store_ref.json", {"store_path": str(memory_store_path), "repo_id": repo_id})
    write_checkpoint(run_dir, "memory_load", question=question)

    analysis_question = _augment_question_with_memory(question, memory_context)

    def _flush_memory(
        status: str,
        *,
        selected_idea: CandidateIdea | None = None,
        selected_hypothesis: CandidateHypothesis | None = None,
        selected_reviews: list[Assessment] | None = None,
        critique: Critique | None = None,
        readiness: ReadinessDecision | None = None,
        repo_context: RepoContext | None = None,
        result_ingestion: ResultIngestion | None = None,
    ) -> None:
        nonlocal memory_store
        memory_store = update_memory_store(
            memory_store,
            repo_id=repo_id,
            run_id=run_dir.name,
            question=question,
            status=status,
            selected_idea=selected_idea,
            selected_hypothesis=selected_hypothesis,
            selected_reviews=selected_reviews,
            critique=critique,
            readiness=readiness,
            repo_context=repo_context,
            result_ingestion=result_ingestion,
        )
        save_memory_store(memory_store_path, memory_store)
        memory_context_after = build_memory_context(memory_store, repo_id=repo_id, question=question)
        write_json(
            run_dir / "memory_writeback.json",
            {
                "status": status,
                "store_path": str(memory_store_path),
                "repo_id": repo_id,
                "memory_context_after": memory_context_after,
                "writeback_report": build_memory_writeback_report(memory_store, repo_id=repo_id, run_id=run_dir.name),
            },
        )
        write_json(
            run_dir / "evolution_summary.json",
            _build_evolution_summary(
                repo_id=repo_id,
                status=status,
                selected_idea=selected_idea,
                selected_hypothesis=selected_hypothesis,
                critique=critique,
                readiness=readiness,
                result_ingestion=result_ingestion,
                memory_context_after=memory_context_after,
            ),
        )

    if manual_only_mode:
        plan = build_query_plan(question, mode=mode)
        search_queries = []
        inspiration_queries = []
        rationale = "manual_only mode: retrieval query generation disabled."
        trace.json_block("Query plan", plan)
        trace.heading("检索改写")
        trace.text("状态", "skipped (manual_only)")
        write_json(run_dir / "query_plan.json", to_plain_dict(plan))
        write_json(run_dir / "search_queries.json", {"queries": search_queries, "inspiration_queries": inspiration_queries, "rationale": rationale})
        write_checkpoint(run_dir, "query_rewrite", question=question, status="skipped", metadata={"manual_only_mode": True})
    elif resume and _exists(run_dir, "query_plan.json", "search_queries.json"):
        plan = _load_json(run_dir / "query_plan.json")
        search_payload = _load_json(run_dir / "search_queries.json")
        search_queries = search_payload.get("queries", [])
        inspiration_queries = search_payload.get("inspiration_queries", [])
        rationale = str(search_payload.get("rationale", ""))
    else:
        plan = build_query_plan(question, mode=mode)
        trace.json_block("Query plan", plan)
        write_json(run_dir / "query_plan.json", to_plain_dict(plan))
        search_queries, inspiration_queries, rationale = generate_search_queries(question, llm)
        trace.heading("检索改写")
        trace.bullet_list("Search queries", search_queries)
        trace.bullet_list("Inspiration queries", inspiration_queries)
        trace.text("Query rewrite rationale", rationale or "no rationale")
        write_json(run_dir / "search_queries.json", {"queries": search_queries, "inspiration_queries": inspiration_queries, "rationale": rationale})
        write_checkpoint(run_dir, "query_rewrite", question=question)

    if manual_only_mode:
        if resume and _exists(run_dir, "domain_core_papers.json", "cross_domain_inspiration_papers.json", "retrieval_diagnostics.json"):
            core_papers = _load_raw_papers(run_dir / "domain_core_papers.json")
            inspiration_papers = _load_raw_papers(run_dir / "cross_domain_inspiration_papers.json")
            diagnostics = _load_json(run_dir / "retrieval_diagnostics.json")
        else:
            core_papers = []
            inspiration_papers = []
            diagnostics = {
                "mode": "manual_only",
                "retrieval_enabled": False,
                "note": "retrieval skipped; papers are expected from manual_papers and literature checkpoint curation.",
            }
            trace.heading("检索")
            trace.text("状态", "skipped (manual_only)")
            write_json(run_dir / "retrieval_diagnostics.json", diagnostics)
            write_json(run_dir / "domain_core_papers.json", to_plain_dict(core_papers))
            write_json(run_dir / "cross_domain_inspiration_papers.json", to_plain_dict(inspiration_papers))
            write_checkpoint(run_dir, "retrieval", question=question, status="skipped", metadata={"manual_only_mode": True})
    elif resume and _exists(run_dir, "domain_core_papers.json", "cross_domain_inspiration_papers.json", "retrieval_diagnostics.json"):
        core_papers = _load_raw_papers(run_dir / "domain_core_papers.json")
        inspiration_papers = _load_raw_papers(run_dir / "cross_domain_inspiration_papers.json")
        diagnostics = _load_json(run_dir / "retrieval_diagnostics.json")
    else:
        core_papers, inspiration_papers, diagnostics = retrieve_papers(plan, queries=search_queries, inspiration_queries=inspiration_queries, llm=llm, max_papers=config.runtime.max_papers, mock=llm.mock)
        trace.heading("检索")
        trace.text("领域核心论文数", str(len(core_papers)))
        trace.text("跨领域灵感论文数", str(len(inspiration_papers)))
        trace.json_block("Retrieval diagnostics", diagnostics)
        trace.json_block("Domain core papers", core_papers)
        trace.json_block("Cross-domain inspiration papers", inspiration_papers)
        write_json(run_dir / "retrieval_diagnostics.json", to_plain_dict(diagnostics))
        write_json(run_dir / "domain_core_papers.json", to_plain_dict(core_papers))
        write_json(run_dir / "cross_domain_inspiration_papers.json", to_plain_dict(inspiration_papers))
        write_checkpoint(run_dir, "retrieval", question=question)

    manual_root = Path.cwd() / "manual_papers"
    manual_seed_report: dict[str, object] | None = None
    if manual_only_mode:
        manual_seed_report = bootstrap_manual_papers(manual_root, profile="diffusion_cache_taylorseer", overwrite=False)
        write_json(run_dir / "manual_paper_seed.json", manual_seed_report)
        trace.heading("Manual paper bootstrap")
        trace.json_block("Seed report", manual_seed_report)

    manual_ingestion = load_manual_papers(manual_root)
    write_json(run_dir / "manual_paper_ingestion.json", to_plain_dict(manual_ingestion.diagnostics))
    if manual_ingestion.papers:
        trace.heading("Manual paper ingestion")
        trace.text("Loaded manual papers", str(len(manual_ingestion.papers)))
        trace.json_block("Manual paper ingestion diagnostics", manual_ingestion.diagnostics)

    if resume and _exists(run_dir, "literature_checkpoint.json", "curated_domain_core_papers.json", "curated_cross_domain_inspiration_papers.json"):
        literature_checkpoint = LiteratureCheckpoint(**_load_json(run_dir / "literature_checkpoint.json"))
        curated_core_papers = _load_raw_papers(run_dir / "curated_domain_core_papers.json")
        curated_inspiration_papers = _load_raw_papers(run_dir / "curated_cross_domain_inspiration_papers.json")
    else:
        literature_checkpoint = _load_or_create_literature_checkpoint(run_dir, core_papers, inspiration_papers, manual_folder_papers=manual_ingestion.papers)
        write_json(run_dir / "literature_checkpoint.json", to_plain_dict(literature_checkpoint))
        if optimizer_fastpath and literature_checkpoint.status == "pending":
            literature_checkpoint.status = "approved"
            literature_checkpoint.summary = f"{literature_checkpoint.summary} Fastpath auto-approved for local optimizer testing."
            literature_checkpoint.recommended_action = "Continue directly into extraction and repo-aware optimizer ideation."
            write_json(run_dir / "literature_checkpoint.json", to_plain_dict(literature_checkpoint))
        if interactive_checkpoints and literature_checkpoint.status == "pending":
            literature_checkpoint = run_literature_checkpoint_dialog(
                run_dir,
                literature_checkpoint,
                core_papers,
                inspiration_papers,
                question=question,
            )
            write_json(run_dir / "literature_checkpoint.json", to_plain_dict(literature_checkpoint))
        if literature_checkpoint.status != "approved":
            trace.heading("等待文献人工确认")
            trace.text("状态", literature_checkpoint.status)
            trace.text("说明", literature_checkpoint.summary)
            trace.bullet_list("Questions", literature_checkpoint.questions)
            write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "waiting_literature_checkpoint" if literature_checkpoint.status == "pending" else "aborted_literature_checkpoint", "literature_checkpoint": to_plain_dict(literature_checkpoint), "retrieval_diagnostics": diagnostics})
            write_checkpoint(run_dir, "literature_checkpoint", question=question, status="waiting_literature_checkpoint" if literature_checkpoint.status == "pending" else "aborted", metadata={"literature_checkpoint_status": literature_checkpoint.status})
            _flush_memory("waiting_literature_checkpoint" if literature_checkpoint.status == "pending" else "aborted_literature_checkpoint")
            return run_dir
        curated_core_papers, curated_inspiration_papers = _apply_literature_checkpoint(core_papers, inspiration_papers, literature_checkpoint)
        write_json(run_dir / "curated_domain_core_papers.json", to_plain_dict(curated_core_papers))
        write_json(run_dir / "curated_cross_domain_inspiration_papers.json", to_plain_dict(curated_inspiration_papers))
        write_checkpoint(run_dir, "literature_checkpoint", question=question, metadata={"literature_checkpoint_status": literature_checkpoint.status})

    min_required_core_papers = 1 if manual_only_mode else 2
    if len(curated_core_papers) < min_required_core_papers:
        trace.heading("中止")
        trace.text("原因", f"人工筛选后的领域核心论文过少（当前 {len(curated_core_papers)}，最低要求 {min_required_core_papers}）。")
        write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "aborted_low_curated_domain_core", "domain_core_papers": len(curated_core_papers), "cross_domain_inspiration_papers": len(curated_inspiration_papers), "literature_checkpoint": to_plain_dict(literature_checkpoint)})
        write_checkpoint(run_dir, "aborted_low_curated_domain_core", question=question, status="aborted")
        _flush_memory("aborted_low_curated_domain_core")
        return run_dir

    if resume and _exists(run_dir, "paper_records.json"):
        records = _load_records(run_dir / "paper_records.json")
    else:
        records = extract_records(curated_core_papers, llm)
        records = [record for record in records if is_synthesis_eligible(record)]
        trace.heading("Extraction")
        trace.json_block("Paper records", records)
        write_json(run_dir / "paper_records.json", to_plain_dict(records))
        write_checkpoint(run_dir, "extraction", question=question)

    validator_result = validate_literature_state(
        curated_core_papers,
        curated_inspiration_papers,
        records,
        diagnostics=diagnostics if isinstance(diagnostics, dict) else to_plain_dict(diagnostics),
        expected_domain_core_count=len(curated_core_papers),
        expected_inspiration_count=len(curated_inspiration_papers),
    )
    validator_decision = decide_validator_gate(validator_result)
    if manual_only_mode and validator_decision.action == "abort":
        validator_decision.action = "request_review"
        validator_decision.status = "waiting_validator_checkpoint"
        validator_decision.requires_human_review = True
        validator_decision.reason = (
            f"{validator_decision.reason} manual_only mode downgraded this abort to human review."
        )
    write_json(run_dir / "pre_output_validator.json", to_plain_dict(validator_result))
    write_json(run_dir / "validator_gate_decision.json", to_plain_dict(validator_decision))
    trace.heading("Pre-output validator")
    trace.json_block("Validator result", validator_result)
    trace.json_block("Validator gate decision", validator_decision)

    if validator_decision.action == "abort":
        write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": validator_decision.status, "validator": to_plain_dict(validator_result), "validator_gate_decision": to_plain_dict(validator_decision)})
        write_checkpoint(run_dir, validator_decision.status, question=question, status="aborted", metadata={"validator_action": validator_decision.action})
        return run_dir

    if validator_decision.action == "request_review":
        validator_checkpoint = _load_or_create_validator_checkpoint(run_dir, validator_result, validator_decision)
        write_json(run_dir / "validator_checkpoint.json", to_plain_dict(validator_checkpoint))
        if optimizer_fastpath and validator_checkpoint.status == "pending":
            validator_checkpoint.status = "approved"
            validator_checkpoint.summary = f"{validator_checkpoint.summary} Fastpath auto-approved for local optimizer testing."
            write_json(run_dir / "validator_checkpoint.json", to_plain_dict(validator_checkpoint))
        if interactive_checkpoints and validator_checkpoint.status == "pending":
            validator_checkpoint = run_validator_checkpoint_dialog(run_dir, validator_checkpoint, to_plain_dict(validator_result), question=question)
            write_json(run_dir / "validator_checkpoint.json", to_plain_dict(validator_checkpoint))
        if validator_checkpoint.status != "approved":
            write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": validator_decision.status, "validator": to_plain_dict(validator_result), "validator_gate_decision": to_plain_dict(validator_decision), "validator_checkpoint": to_plain_dict(validator_checkpoint)})
            write_checkpoint(run_dir, "validator_checkpoint", question=question, status=validator_decision.status if validator_checkpoint.status == "pending" else "aborted", metadata={"validator_action": validator_decision.action, "validator_checkpoint_status": validator_checkpoint.status})
            _flush_memory(validator_decision.status if validator_checkpoint.status == "pending" else "aborted_validator_checkpoint")
            return run_dir
        write_checkpoint(run_dir, "validator_checkpoint", question=question, status="ok", metadata={"validator_action": validator_decision.action, "validator_checkpoint_status": validator_checkpoint.status})

    pre_idea_repo_context = RepoContext(repo_root=str(repo_root or ""), status="skipped", repo_summary="pre-idea repo context was skipped")
    if repo_root is not None:
        pre_idea_repo_request = RepoContextRequest(
            repo_root=str(repo_root),
            focus_idea_ids=[],
            user_hints=list(repo_hints or []),
        )
        write_json(run_dir / "pre_idea_repo_context_request.json", to_plain_dict(pre_idea_repo_request))
        pre_idea_repo_context = build_repo_context(pre_idea_repo_request, [])
        write_json(run_dir / "pre_idea_repo_context.json", to_plain_dict(pre_idea_repo_context))
        trace.heading("Pre-idea repo scout")
        trace.text("状态", pre_idea_repo_context.status)
        trace.text("摘要", pre_idea_repo_context.repo_summary)

    if resume and _exists(run_dir, "candidate_ideas.json"):
        candidate_ideas = _load_candidate_ideas(run_dir / "candidate_ideas.json")
    else:
        idea_agent = IdeaAgent(llm, trace)
        missing_spot_agent = MissingSpotAgent(llm, trace)
        idea_candidates = idea_agent.run(
            question=analysis_question,
            records=records,
            inspiration_records=[],
            repo_context=pre_idea_repo_context,
            max_ideas=8,
        )
        missing_candidates = missing_spot_agent.discover(
            question=analysis_question,
            records=records,
            repo_context=pre_idea_repo_context,
            max_ideas=2,
        )
        write_json(
            run_dir / "candidate_idea_sources.json",
            {
                "idea_agent_candidates": to_plain_dict(idea_candidates),
                "missing_spot_candidates": to_plain_dict(missing_candidates),
            },
        )
        candidate_ideas = _merge_candidate_ideas(idea_candidates, missing_candidates, max_ideas=10)
        write_json(run_dir / "candidate_ideas.json", to_plain_dict(candidate_ideas))
        write_checkpoint(run_dir, "idea_expansion", question=question)

    if resume and _exists(run_dir, "specialist_assessments.json", "candidate_hypotheses.json", "critique.json", "readiness.json", "repo_binding.json"):
        all_assessments = _load_assessments(run_dir / "specialist_assessments.json")
        hypotheses = _load_hypotheses(run_dir / "candidate_hypotheses.json")
        critique = Critique(**_load_json(run_dir / "critique.json"))
        readiness = ReadinessDecision(**_load_json(run_dir / "readiness.json"))
        repo_match = _load_repo_match(run_dir / "repo_binding.json")
        selected = hypotheses[0]
        selected_idea = next((idea for idea in candidate_ideas if idea.idea_id == selected.source_idea_id), candidate_ideas[0])
        idea_rounds = _load_idea_rounds(run_dir)
        curated_ideas = _load_candidate_ideas(run_dir / "curated_candidate_ideas.json") if (run_dir / "curated_candidate_ideas.json").exists() else [selected_idea]
        idea_checkpoint = IdeaCheckpoint(**_load_json(run_dir / "idea_checkpoint.json")) if (run_dir / "idea_checkpoint.json").exists() else None
        repo_context = _load_repo_context(run_dir / "repo_context.json") if (run_dir / "repo_context.json").exists() else RepoContext(repo_root=str(repo_root or ""), status="skipped", repo_summary="repo_context stage was skipped")
    else:
        all_assessments = []
        idea_rounds = []
        current_ideas = list(candidate_ideas)
        repo_context = RepoContext(repo_root=str(repo_root or ""), status="skipped", repo_summary="repo_context stage not reached yet")
        for round_index in range(1, 3):
            if round_index == 1:
                round_assessments = []
                for idea in current_ideas:
                    idea_records = [record for record in records if record.paper_id in idea.supporting_paper_ids] or records
                    context = AgentContext(
                        question=analysis_question,
                        records=idea_records,
                        ideas=current_ideas,
                        active_idea=idea,
                        validator_result=to_plain_dict(validator_result),
                        memory_context=memory_context,
                    )
                    round_assessments.extend([
                        SotaAgent(llm, trace).run(context),
                        BenchmarkAgent(llm, trace).run(context),
                        ProtocolAgent(llm, trace).run(context),
                    ])
                all_assessments.extend(round_assessments)
            else:
                active_ids = {idea.idea_id for idea in current_ideas}
                round_assessments = [item for item in all_assessments if item.idea_id in active_ids]
                if not round_assessments:
                    break
            next_ideas, loop_history = run_idea_loop(current_ideas, round_assessments, round_index=round_index, trace=trace)
            round_payload = {"round_index": round_index, "ideas": to_plain_dict(current_ideas), "assessments": to_plain_dict(round_assessments), "loop_history": to_plain_dict(loop_history), "next_ideas": to_plain_dict(next_ideas)}
            idea_rounds.append(round_payload)
            write_json(run_dir / f"idea_round_{round_index}.json", round_payload)
            current_ideas = [idea for idea in next_ideas if idea.status in {"ready_for_debate", "refine"}]
            if current_ideas and all(idea.status == "ready_for_debate" for idea in current_ideas):
                break
        surviving_ideas = [idea for idea in current_ideas if idea.status == "ready_for_debate"] or [idea for idea in current_ideas if idea.status != "drop"]
        if not surviving_ideas:
            trace.heading("中止")
            trace.text("原因", "idea loop 未产出可继续收敛的方向。")
            write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "aborted_no_surviving_ideas"})
            write_checkpoint(run_dir, "aborted_no_surviving_ideas", question=question, status="aborted")
            _flush_memory("aborted_no_surviving_ideas")
            return run_dir

        write_json(run_dir / "specialist_assessments.json", to_plain_dict(all_assessments))

        idea_checkpoint = _load_or_create_idea_checkpoint(run_dir, surviving_ideas, all_assessments)
        write_json(run_dir / "idea_checkpoint.json", to_plain_dict(idea_checkpoint))
        if optimizer_fastpath and idea_checkpoint.status == "pending":
            idea_checkpoint.status = "approved"
            idea_checkpoint.summary = f"{idea_checkpoint.summary} Fastpath auto-approved for local optimizer testing."
            idea_checkpoint.recommended_action = "Continue directly into repo binding and patch compression."
            write_json(run_dir / "idea_checkpoint.json", to_plain_dict(idea_checkpoint))
        if interactive_checkpoints and idea_checkpoint.status == "pending":
            idea_checkpoint = run_idea_checkpoint_dialog(
                run_dir,
                idea_checkpoint,
                surviving_ideas,
                all_assessments,
                question=question,
            )
            write_json(run_dir / "idea_checkpoint.json", to_plain_dict(idea_checkpoint))
        if idea_checkpoint.status != "approved":
            trace.heading("等待 idea 人工确认")
            trace.text("状态", idea_checkpoint.status)
            trace.text("说明", idea_checkpoint.summary)
            trace.bullet_list("Questions", idea_checkpoint.questions)
            write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "waiting_idea_checkpoint" if idea_checkpoint.status == "pending" else "aborted_idea_checkpoint", "candidate_ideas": to_plain_dict(candidate_ideas), "idea_rounds": to_plain_dict(idea_rounds), "idea_checkpoint": to_plain_dict(idea_checkpoint)})
            write_checkpoint(run_dir, "idea_checkpoint", question=question, status="waiting_idea_checkpoint" if idea_checkpoint.status == "pending" else "aborted", metadata={"idea_checkpoint_status": idea_checkpoint.status})
            _flush_memory("waiting_idea_checkpoint" if idea_checkpoint.status == "pending" else "aborted_idea_checkpoint")
            return run_dir

        curated_ideas = _apply_idea_checkpoint(surviving_ideas, idea_checkpoint)
        if not curated_ideas:
            trace.heading("中止")
            trace.text("原因", "人工筛选后的 idea 集为空，无法继续 hypothesis 收敛。")
            write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "aborted_empty_curated_ideas", "idea_checkpoint": to_plain_dict(idea_checkpoint)})
            write_checkpoint(run_dir, "aborted_empty_curated_ideas", question=question, status="aborted")
            _flush_memory("aborted_empty_curated_ideas")
            return run_dir
        write_json(run_dir / "curated_candidate_ideas.json", to_plain_dict(curated_ideas))
        write_checkpoint(run_dir, "idea_checkpoint", question=question, metadata={"idea_checkpoint_status": idea_checkpoint.status})

        repo_request = RepoContextRequest(
            repo_root=str(repo_root) if repo_root is not None else "",
            focus_idea_ids=[idea.idea_id for idea in curated_ideas],
            user_hints=list(repo_hints or []),
        )
        write_json(run_dir / "repo_context_request.json", to_plain_dict(repo_request))
        repo_context = build_repo_context(repo_request if repo_request.repo_root else None, curated_ideas)
        write_json(run_dir / "repo_context.json", to_plain_dict(repo_context))
        trace.heading("Repo Context")
        trace.text("Status", repo_context.status)
        trace.text("Summary", repo_context.repo_summary)
        if repo_context.recommended_idea_id:
            trace.text("Recommended idea", repo_context.recommended_idea_id)
            fit_lookup = {item.idea_id: item.fit_score for item in repo_context.idea_repo_fit}
            curated_ideas = sorted(
                curated_ideas,
                key=lambda idea: fit_lookup.get(idea.idea_id, 0.0) + _memory_idea_bonus(idea, memory_context),
                reverse=True,
            )

        patch_candidates = _build_patch_candidates(curated_ideas, all_assessments, repo_context, memory_context)
        write_json(run_dir / "patch_candidates.json", patch_candidates)

        debate = DebateAgent(trace).run(curated_ideas, all_assessments)
        write_json(
            run_dir / "survivor_selection.json",
            {
                "chosen_idea_id": debate.chosen_idea_id,
                "chosen_direction": debate.chosen_direction,
                "rejected_idea_id": debate.rejected_idea_id,
                "rejected_direction": debate.rejected_direction,
                "reason": debate.reason,
                "evidence": debate.evidence,
                "merge_suggestions": debate.merge_suggestions or [],
            },
        )
        hypotheses = build_hypotheses(question, curated_ideas, all_assessments, debate, trace, max_hypotheses=config.runtime.max_hypotheses)
        write_json(run_dir / "candidate_hypotheses.json", to_plain_dict(hypotheses))

        selected = hypotheses[0]
        selected_idea = next((idea for idea in curated_ideas if idea.idea_id == selected.source_idea_id), curated_ideas[0])
        selected_reviews = [item for item in all_assessments if item.idea_id == selected_idea.idea_id]
        critique = CriticAgent(trace).run(selected_idea, selected_reviews)
        write_json(run_dir / "critique.json", to_plain_dict(critique))
        write_json(run_dir / "tot_reflection.json", _build_tot_reflection(selected_idea, selected_reviews, critique))

        repo_match = bind_repo(question=question, idea=selected_idea, hypothesis=selected, repo_root=repo_root)
        write_json(run_dir / "repo_binding.json", to_plain_dict(repo_match))
        readiness = evaluate_readiness(selected_idea, selected_reviews, repo_match)
        write_json(run_dir / "readiness.json", to_plain_dict(readiness))
        _flush_memory(
            "post_hypothesis_selection",
            selected_idea=selected_idea,
            selected_hypothesis=selected,
            selected_reviews=selected_reviews,
            critique=critique,
            readiness=readiness,
            repo_context=repo_context,
        )
        write_checkpoint(run_dir, "hypothesis_selection", question=question)

    if not readiness.ready_for_planning and not manual_only_mode:
        trace.heading("中止")
        trace.text("原因", readiness.summary)
        trace.bullet_list("Blocking issues", readiness.blocking_issues)
        trace.bullet_list("Critic must-fix items", critique.must_fix_before_experiment)
        write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "aborted_readiness_gate", "selected_idea": to_plain_dict(selected_idea), "curated_ideas": to_plain_dict(curated_ideas), "critique": to_plain_dict(critique), "repo_binding": to_plain_dict(repo_match), "readiness": to_plain_dict(readiness)})
        write_checkpoint(run_dir, "aborted_readiness_gate", question=question, status="aborted")
        _flush_memory(
            "aborted_readiness_gate",
            selected_idea=selected_idea,
            selected_hypothesis=selected,
            selected_reviews=selected_reviews,
            critique=critique,
            readiness=readiness,
            repo_context=repo_context,
        )
        return run_dir
    if not readiness.ready_for_planning and manual_only_mode:
        trace.heading("Readiness override")
        trace.text("模式", "manual_only")
        trace.text("处理", "readiness hard stop disabled; final go/no-go will be decided at human checkpoint")
        trace.text("Readiness summary", readiness.summary)
        if readiness.blocking_issues:
            trace.bullet_list("Blocking issues", readiness.blocking_issues)

    human_checkpoint = _load_or_create_human_checkpoint(run_dir, selected, critique, readiness, repo_match)
    if optimizer_fastpath and human_checkpoint.status == "pending":
        human_checkpoint.status = "approved"
        human_checkpoint.summary = f"{human_checkpoint.summary} Fastpath auto-approved for end-to-end optimizer execution."
        human_checkpoint.recommended_action = "Continue directly into experiment planning and execution."
    write_json(run_dir / "human_checkpoint.json", to_plain_dict(human_checkpoint))
    if human_checkpoint.status != "approved":
        trace.heading("等待人工确认")
        trace.text("状态", human_checkpoint.status)
        trace.text("说明", human_checkpoint.summary)
        trace.bullet_list("Questions", human_checkpoint.questions)
        write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "question": question, "status": "waiting_human_checkpoint" if human_checkpoint.status == "pending" else "aborted_human_checkpoint", "selected_idea": to_plain_dict(selected_idea), "curated_ideas": to_plain_dict(curated_ideas), "critique": to_plain_dict(critique), "repo_binding": to_plain_dict(repo_match), "readiness": to_plain_dict(readiness), "human_checkpoint": to_plain_dict(human_checkpoint)})
        write_checkpoint(run_dir, "human_checkpoint", question=question, status="waiting_human_checkpoint" if human_checkpoint.status == "pending" else "aborted", metadata={"human_checkpoint_status": human_checkpoint.status})
        _flush_memory(
            "waiting_human_checkpoint" if human_checkpoint.status == "pending" else "aborted_human_checkpoint",
            selected_idea=selected_idea,
            selected_hypothesis=selected,
            selected_reviews=selected_reviews,
            critique=critique,
            readiness=readiness,
            repo_context=repo_context,
        )
        return run_dir

    write_checkpoint(run_dir, "human_checkpoint", question=question, status="ok", metadata={"human_checkpoint_status": human_checkpoint.status})

    flux_request = _load_flux_request(run_dir / "flux_experiment_request.json")
    flux_remote_execution = _load_json(run_dir / "flux_remote_execution.json") if (run_dir / "flux_remote_execution.json").exists() else None
    if resume and _exists(run_dir, "experiment_plan.json", "experiment_workspace.json", "experiment_backend_request.json", "experiment_report.json", "experiment_validation.json", "patch_execution.json", "short_eval_results.json", "survivors_after_short_eval.json", "result_ingestion.json"):
        experiment_plan = _load_json(run_dir / "experiment_plan.json")
        workspace = ExperimentWorkspace(**_load_json(run_dir / "experiment_workspace.json"))
        backend_request = ExperimentBackendRequest(**_load_json(run_dir / "experiment_backend_request.json"))
        ssh_remote_request = _load_ssh_remote_request(run_dir / "experiment_ssh_remote_request.json")
        experiment_report = ExperimentReport(**_load_json(run_dir / "experiment_report.json"))
        validation = ExperimentValidation(**_load_json(run_dir / "experiment_validation.json"))
        patch_execution = _load_json(run_dir / "patch_execution.json")
        short_eval_result = _load_json(run_dir / "short_eval_results.json")
        eval_survivor = _load_json(run_dir / "survivors_after_short_eval.json")
        result_ingestion = ResultIngestion(**_load_json(run_dir / "result_ingestion.json"))
        baseline_vs_modified = _load_json(run_dir / "baseline_vs_modified.json") if (run_dir / "baseline_vs_modified.json").exists() else {
            "experiment_id": workspace.experiment_id,
            "baseline_result": experiment_report.baseline_result,
            "modified_result": experiment_report.modified_result,
            "delta": experiment_report.delta,
            "supports_hypothesis": experiment_report.supports_hypothesis,
            "result_status": result_ingestion.status,
            "next_action": result_ingestion.next_action,
        }
    else:
        if flux_request is None and _should_prepare_flux(question, config, repo_match):
            flux_request = FluxInterfaceAgent(llm, trace, config.flux).run(FluxInterfaceContext(question=question, hypothesis=selected, critique=critique))
            write_json(run_dir / "flux_experiment_request.json", to_plain_dict(flux_request))

        experiment_plan = plan_experiment(
            question,
            selected,
            _last_protocol_review(all_assessments, selected_idea.idea_id),
            trace,
            selected_idea=selected_idea,
            repo_match=repo_match,
            flux_request=flux_request,
        )
        write_json(run_dir / "experiment_plan.json", to_plain_dict(experiment_plan))
        write_checkpoint(run_dir, "experiment_planning", question=question)

        workspace = setup_experiment_workspace(experiment_plan, scouting_run_dir=run_dir, lab_root=config.runtime.lab_root, trace=trace, flux_request=flux_request)
        write_json(run_dir / "experiment_workspace.json", to_plain_dict(workspace))

        backend_request = initialize_backend_request(experiment_plan, workspace, config.autodl, trace)
        write_json(run_dir / "experiment_backend_request.json", to_plain_dict(backend_request))

        ssh_remote_request = initialize_ssh_remote_request(experiment_plan, workspace, config.ssh_remote, trace)
        if ssh_remote_request is not None:
            write_json(run_dir / "experiment_ssh_remote_request.json", to_plain_dict(ssh_remote_request))

        experiment_report = initialize_experiment_report(experiment_plan, workspace, trace)
        write_json(run_dir / "experiment_report.json", to_plain_dict(experiment_report))

        validation = validate_experiment_workspace(experiment_plan, workspace, trace, flux_request=flux_request)
        write_json(run_dir / "experiment_validation.json", to_plain_dict(validation))

        patch_execution = execute_patch_plan(experiment_plan, workspace, trace)
        write_json(run_dir / "patch_execution.json", to_plain_dict(patch_execution))

        short_eval_result = run_short_eval(experiment_plan, workspace, patch_execution, trace)
        write_json(run_dir / "short_eval_results.json", to_plain_dict(short_eval_result))

        eval_survivor = select_survivor_after_short_eval(experiment_plan, workspace, patch_execution, short_eval_result, trace)
        write_json(run_dir / "survivors_after_short_eval.json", to_plain_dict(eval_survivor))
        _flush_memory(
            "post_short_eval",
            selected_idea=selected_idea,
            selected_hypothesis=selected,
            selected_reviews=selected_reviews,
            critique=critique,
            readiness=readiness,
            repo_context=repo_context,
        )

        if _should_auto_run_flux_suite(config, flux_request):
            flux_remote_execution = _run_flux_remote_suite(
                run_dir=run_dir,
                workspace=workspace,
                flux_request=flux_request,
                config=config,
                trace=trace,
            )
            experiment_report = ExperimentReport(**_load_json(run_dir / "experiment_report.json"))
            result_ingestion = ResultIngestion(**_load_json(run_dir / "result_ingestion.json"))
            baseline_vs_modified = _load_json(run_dir / "baseline_vs_modified.json")
        else:
            result_ingestion = ingest_experiment_results(experiment_plan, workspace, trace)
            write_json(run_dir / "result_ingestion.json", to_plain_dict(result_ingestion))
            baseline_vs_modified = {
                "experiment_id": workspace.experiment_id,
                "baseline_result": experiment_report.baseline_result,
                "modified_result": experiment_report.modified_result,
                "delta": experiment_report.delta,
                "supports_hypothesis": experiment_report.supports_hypothesis,
                "result_status": result_ingestion.status,
                "next_action": result_ingestion.next_action,
            }
            write_json(run_dir / "baseline_vs_modified.json", baseline_vs_modified)

    summary = {
        "run_dir": str(run_dir),
        "system_name": "MYGO",
        "question": question,
        "literature_checkpoint": to_plain_dict(literature_checkpoint),
        "candidate_ideas": to_plain_dict(candidate_ideas),
        "idea_rounds": to_plain_dict(idea_rounds),
        "idea_checkpoint": to_plain_dict(idea_checkpoint) if idea_checkpoint is not None else None,
        "curated_ideas": to_plain_dict(curated_ideas),
        "repo_context": to_plain_dict(repo_context),
        "memory_context": memory_context,
        "selected_hypothesis": asdict(selected),
        "critique": to_plain_dict(critique),
        "repo_binding": to_plain_dict(repo_match),
        "readiness": to_plain_dict(readiness),
        "human_checkpoint": to_plain_dict(human_checkpoint),
        "experiment_plan": to_plain_dict(experiment_plan),
        "experiment_workspace": asdict(workspace),
        "flux_experiment_request": to_plain_dict(flux_request),
        "flux_remote_execution": to_plain_dict(flux_remote_execution),
        "experiment_backend_request": asdict(backend_request),
        "experiment_ssh_remote_request": to_plain_dict(ssh_remote_request),
        "experiment_report": asdict(experiment_report),
        "experiment_validation": asdict(validation),
        "patch_execution": to_plain_dict(patch_execution),
        "short_eval_result": to_plain_dict(short_eval_result),
        "eval_survivor": to_plain_dict(eval_survivor),
        "baseline_vs_modified": baseline_vs_modified,
        "result_ingestion": asdict(result_ingestion),
    }
    write_json(run_dir / "summary.json", summary)
    _flush_memory(
        "complete",
        selected_idea=selected_idea,
        selected_hypothesis=selected,
        selected_reviews=selected_reviews,
        critique=critique,
        readiness=readiness,
        repo_context=repo_context,
        result_ingestion=result_ingestion,
    )
    write_checkpoint(run_dir, "complete", question=question)
    return run_dir


def _exists(run_dir: Path, *names: str) -> bool:
    return all((run_dir / name).exists() for name in names)


def _load_json(path: Path) -> dict | list:
    return read_json(path)


def _load_raw_papers(path: Path) -> list[RawPaper]:
    payload = _load_json(path)
    return [RawPaper(**dict(item)) for item in payload]


def _load_records(path: Path) -> list[PaperRecord]:
    payload = _load_json(path)
    records = []
    for item in payload:
        item = dict(item)
        item["evidence_spans"] = [dict(span) for span in item.get("evidence_spans", [])]
        records.append(PaperRecord(**item))
    return records


def _load_candidate_ideas(path: Path) -> list[CandidateIdea]:
    return [CandidateIdea(**dict(item)) for item in _load_json(path)]


def _load_assessments(path: Path) -> list[Assessment]:
    return [Assessment(**dict(item)) for item in _load_json(path)]


def _load_hypotheses(path: Path) -> list[CandidateHypothesis]:
    return [CandidateHypothesis(**dict(item)) for item in _load_json(path)]


def _load_repo_match(path: Path):
    from research_scout.models import RepoMatch

    return RepoMatch(**dict(_load_json(path)))


def _load_repo_context(path: Path) -> RepoContext:
    return RepoContext(**dict(_load_json(path)))


def _load_idea_rounds(run_dir: Path) -> list[dict[str, object]]:
    rounds = []
    for path in sorted(run_dir.glob("idea_round_*.json")):
        rounds.append(_load_json(path))
    return rounds


def _load_ssh_remote_request(path: Path) -> SSHRemoteRequest | None:
    if not path.exists():
        return None
    return SSHRemoteRequest(**_load_json(path))


def _merge_candidate_ideas(primary: list[CandidateIdea], secondary: list[CandidateIdea], *, max_ideas: int) -> list[CandidateIdea]:
    merged: list[CandidateIdea] = []
    seen_keys: set[str] = set()
    for idea in [*primary, *secondary]:
        title_key = idea.title.strip().lower()
        claim_key = idea.core_claim.strip().lower()
        key = f"{title_key}::{claim_key}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(idea)
        if len(merged) >= max_ideas:
            break
    return merged

def _load_or_create_literature_checkpoint(
    run_dir: Path,
    core_papers: list[RawPaper],
    inspiration_papers: list[RawPaper],
    *,
    manual_folder_papers: list[dict[str, object]] | None = None,
) -> LiteratureCheckpoint:
    path = run_dir / "literature_checkpoint.json"
    manual_folder_papers = list(manual_folder_papers or [])
    if path.exists():
        payload = _load_json(path)
        if isinstance(payload, dict):
            checkpoint = LiteratureCheckpoint(**payload)
            checkpoint.manual_papers = _merge_manual_papers(checkpoint.manual_papers, manual_folder_papers)
            return checkpoint
    return LiteratureCheckpoint(
        checkpoint_id=f"{run_dir.name}-literature-gate",
        stage="post_retrieval_pre_extraction",
        status="pending",
        required=True,
        summary="先看文献池是否靠谱，再决定要不要进入抽取。你可以删 paper、pin paper、补自己的 paper。确认后把 status 改成 approved，再 --resume。",
        questions=[
            "Do the selected domain-core papers really match the research question?",
            "Should any retrieved papers be dropped, pinned, or reclassified as inspiration only?",
            "Do you want to add your own papers before extraction starts?",
        ],
        recommended_action="建议先读 context_files，再修改 selected_domain_paper_ids / dropped_paper_ids / pinned_paper_ids / manual_papers，确认后把 status 改成 approved。",
        context_files=[str(run_dir / "domain_core_papers.json"), str(run_dir / "cross_domain_inspiration_papers.json"), str(run_dir / "retrieval_diagnostics.json")],
        selected_domain_paper_ids=[paper.paper_id for paper in core_papers],
        selected_inspiration_paper_ids=[paper.paper_id for paper in inspiration_papers],
        manual_papers=_merge_manual_papers([], manual_folder_papers),
    )


def _apply_literature_checkpoint(core_papers: list[RawPaper], inspiration_papers: list[RawPaper], checkpoint: LiteratureCheckpoint) -> tuple[list[RawPaper], list[RawPaper]]:
    domain_lookup = {paper.paper_id: paper for paper in core_papers}
    inspiration_lookup = {paper.paper_id: paper for paper in inspiration_papers}
    dropped = set(checkpoint.dropped_paper_ids)
    domain_selected = checkpoint.selected_domain_paper_ids or [paper.paper_id for paper in core_papers]
    inspiration_selected = checkpoint.selected_inspiration_paper_ids or [paper.paper_id for paper in inspiration_papers]
    pinned = list(dict.fromkeys(checkpoint.pinned_paper_ids))

    curated_core = [domain_lookup[paper_id] for paper_id in domain_selected if paper_id in domain_lookup and paper_id not in dropped]
    curated_inspiration = [inspiration_lookup[paper_id] for paper_id in inspiration_selected if paper_id in inspiration_lookup and paper_id not in dropped]

    for index, payload in enumerate(checkpoint.manual_papers, start=1):
        if str(payload.get("manual_bucket", "")).strip().lower() == "rejected":
            continue
        manual_paper = screen_raw_paper(manual_payload_to_raw_paper(payload, index=index))
        if _paper_exists(curated_core, manual_paper) or _paper_exists(curated_inspiration, manual_paper):
            continue
        if manual_paper.paper_state == "accepted_core":
            curated_core.append(manual_paper)
        elif manual_paper.paper_state == "inspiration_only":
            curated_inspiration.append(manual_paper)

    return _sort_raw_papers(curated_core, pinned), _sort_raw_papers(curated_inspiration, pinned)


def _merge_manual_papers(existing: list[dict[str, object]], incoming: list[dict[str, object]]) -> list[dict[str, object]]:
    merged = list(existing)
    known_keys = {_manual_key(payload) for payload in merged}
    for payload in incoming:
        key = _manual_key(payload)
        if key in known_keys:
            continue
        merged.append(payload)
        known_keys.add(key)
    return merged


def _manual_key(payload: dict[str, object]) -> str:
    path_value = str(payload.get("ingestion_path", "")).strip().lower()
    if path_value:
        return f"path:{path_value}"
    paper_id = str(payload.get("paper_id", "")).strip().lower()
    if paper_id:
        return f"paper_id:{paper_id}"
    title = str(payload.get("title", "")).strip().lower()
    return f"title:{title}"


def _paper_exists(existing: list[RawPaper], candidate: RawPaper) -> bool:
    candidate_title = candidate.title.strip().lower()
    for paper in existing:
        if paper.paper_id == candidate.paper_id:
            return True
        if paper.title.strip().lower() == candidate_title:
            return True
    return False


def _sort_raw_papers(papers: list[RawPaper], pinned_ids: list[str]) -> list[RawPaper]:
    pinned_lookup = {paper_id: index for index, paper_id in enumerate(pinned_ids)}
    return sorted(papers, key=lambda paper: (0 if paper.paper_id in pinned_lookup else 1, pinned_lookup.get(paper.paper_id, 9999), -(paper.relevance_score or 0.0), paper.title))


def _load_or_create_idea_checkpoint(run_dir: Path, ideas: list[CandidateIdea], assessments: list[Assessment]) -> IdeaCheckpoint:
    path = run_dir / "idea_checkpoint.json"
    if path.exists():
        payload = _load_json(path)
        if isinstance(payload, dict):
            return IdeaCheckpoint(**payload)

    strong_ids = []
    for idea in ideas:
        reviews = [item for item in assessments if item.idea_id == idea.idea_id]
        if not reviews:
            continue
        confidence = sum(item.confidence for item in reviews) / len(reviews)
        if confidence >= 0.6:
            strong_ids.append(idea.idea_id)

    return IdeaCheckpoint(
        checkpoint_id=f"{run_dir.name}-idea-gate",
        stage="post_specialist_pre_hypothesis",
        status="pending",
        required=True,
        summary="先从候选 idea 里挑你想继续打磨的方向。你可以保留、删除、pin，也可以加 user_constraints。确认后把 status 改成 approved，再 --resume。",
        questions=[
            "Which ideas are worth carrying into debate and hypothesis compression?",
            "Do any ideas look structurally wrong, derivative, or outside your intended scope?",
            "Do you want to add constraints before the system compresses ideas into hypotheses?",
        ],
        recommended_action="建议先读 context_files，再修改 selected_domain_paper_ids / dropped_paper_ids / pinned_paper_ids / manual_papers，确认后把 status 改成 approved。",
        context_files=[str(run_dir / "candidate_ideas.json"), str(run_dir / "specialist_assessments.json")],
        selected_idea_ids=strong_ids or [idea.idea_id for idea in ideas],
    )


def _apply_idea_checkpoint(ideas: list[CandidateIdea], checkpoint: IdeaCheckpoint) -> list[CandidateIdea]:
    lookup = {idea.idea_id: idea for idea in ideas}
    dropped = set(checkpoint.dropped_idea_ids)
    selected_ids = checkpoint.selected_idea_ids or [idea.idea_id for idea in ideas]
    curated = [lookup[idea_id] for idea_id in selected_ids if idea_id in lookup and idea_id not in dropped]
    pinned_lookup = {idea_id: index for index, idea_id in enumerate(checkpoint.pinned_idea_ids)}
    return sorted(curated, key=lambda idea: (0 if idea.idea_id in pinned_lookup else 1, pinned_lookup.get(idea.idea_id, 9999), idea.idea_id))

def _load_or_create_validator_checkpoint(run_dir: Path, validator_result, validator_decision) -> ValidationCheckpoint:
    path = run_dir / "validator_checkpoint.json"
    if path.exists():
        payload = _load_json(path)
        if isinstance(payload, dict):
            return ValidationCheckpoint(**payload)
    return ValidationCheckpoint(
        checkpoint_id=f"{run_dir.name}-validator-gate",
        stage="post_extraction_pre_idea",
        status="pending",
        required=True,
        summary=validator_decision.reason,
        questions=[
            "Do you accept continuing with the current validator warnings?",
            f"Current validator confidence: {validator_result.confidence}",
            "Should the run continue, or should the literature set be revised first?",
        ],
        recommended_action="Review pre_output_validator.json and validator_gate_decision.json, then approve to continue or reject to stop.",
        context_files=[str(run_dir / "pre_output_validator.json"), str(run_dir / "validator_gate_decision.json")],
    )


def _load_or_create_human_checkpoint(run_dir: Path, hypothesis: CandidateHypothesis, critique: Critique, readiness: ReadinessDecision, repo_match) -> HumanCheckpoint:
    path = run_dir / "human_checkpoint.json"
    if path.exists():
        payload = _load_json(path)
        if isinstance(payload, dict):
            return HumanCheckpoint(**payload)
    return HumanCheckpoint(
        checkpoint_id=f"{hypothesis.hypothesis_id}-human-gate",
        stage="pre_experiment_planning",
        status="pending",
        required=True,
        summary="这是进入实验规划前的最后人工关口。建议先看 critique、readiness、repo_binding，再决定是否继续。确认后把 status 改成 approved 或 rejected，再 --resume。",
        questions=[
            f"Does the novelty story justify continuing despite novelty risk: {critique.novelty_risk}",
            f"Are the must-fix items acceptable for a first experiment: {', '.join(critique.must_fix_before_experiment) or 'none'}",
            f"Is repo binding credible enough to proceed: {repo_match.repo_name} / {repo_match.repo_url}",
            f"Does readiness summary support planning: {readiness.summary}",
        ],
        recommended_action="建议结合 critique.revision_plan、readiness.blocking_issues 和 repo_binding 一起判断，再修改 status。",
        context_files=[str(run_dir / "critique.json"), str(run_dir / "readiness.json"), str(run_dir / "repo_binding.json"), str(run_dir / "candidate_hypotheses.json")],
    )


def _last_protocol_review(assessments: list[Assessment], idea_id: str) -> Assessment:
    for item in reversed(assessments):
        if item.idea_id == idea_id and item.agent_name == "protocol":
            return item
    for item in reversed(assessments):
        if item.agent_name == "protocol":
            return item
    return Assessment(agent_name="protocol", idea_id=idea_id, summary="protocol review missing")


def _should_prepare_flux(question: str, config: AppConfig, repo_match: RepoMatch | None = None) -> bool:
    if not config.flux.enabled:
        return False
    if repo_match is not None and "flux" not in repo_match.repo_name.lower():
        return False
    lowered = question.lower()
    if "flux" in lowered:
        return True
    return repo_match is not None and "flux" in repo_match.repo_name.lower() and Path(config.flux.local_repo_path).exists()


def _should_auto_run_flux_suite(config: AppConfig, flux_request: FluxExperimentRequest | None) -> bool:
    if flux_request is None or not flux_request.enabled:
        return False
    if not config.flux.remote_host.strip():
        return False
    modified_repo_root = Path(flux_request.source_repo_path)
    return modified_repo_root.exists()


def _run_flux_remote_suite(
    *,
    run_dir: Path,
    workspace: ExperimentWorkspace,
    flux_request: FluxExperimentRequest | None,
    config: AppConfig,
    trace: TraceRecorder,
) -> dict[str, object]:
    if flux_request is None or not flux_request.enabled:
        raise ValueError("flux_request is required for remote FLUX execution")

    modified_repo_root = Path(workspace.worktree_dir) / flux_request.target_repo_dirname
    baseline_repo_root = Path(flux_request.source_repo_path).resolve()
    guard = _evaluate_single_variable_guard(
        baseline_repo_root=baseline_repo_root,
        modified_repo_root=modified_repo_root.resolve(),
    )
    write_json(run_dir / "single_variable_guard.json", guard)
    (run_dir / "baseline_modified_diff.txt").write_text(str(guard.get("diff_text", "")), encoding="utf-8")
    trace.heading("single-variable guard")
    trace.json_block("Guard report", guard)
    if not bool(guard.get("passed", False)):
        raise RuntimeError(f"single-variable guard blocked remote run: {'; '.join(guard.get('violations', []))}")

    prompt = flux_request.prompt_items[0].strip() if flux_request.prompt_items else "A red colored car."
    if not prompt:
        prompt = "A red colored car."

    request_payload = {
        "enabled": True,
        "host": config.flux.remote_host,
        "port": config.flux.remote_port,
        "user": config.flux.remote_user,
        "password_env": config.flux.remote_password_env,
        "conda_env": config.flux.remote_conda_env,
        "baseline_remote_repo_root": config.flux.remote_baseline_repo_root,
        "remote_work_root": config.flux.remote_work_root,
        "modified_local_repo_root": str(modified_repo_root),
        "local_report_root": str((config.runtime.lab_root / "reports" / "remote_flux_experiments").resolve()),
        "adopt_run_dir": str(run_dir.resolve()),
        "prompt": prompt,
        "steps": flux_request.num_steps,
        "width": flux_request.width,
        "height": flux_request.height,
        "guidance": flux_request.guidance,
        "seed": flux_request.seed,
        "model_name": flux_request.model_name,
        "skip_flops_eval": config.flux.skip_flops_eval,
    }
    write_json(run_dir / "flux_remote_request.json", request_payload)
    trace.heading("flux remote execution")
    trace.json_block("Flux remote request", request_payload)

    try:
        payload = run_remote_flux_experiment(
            host=config.flux.remote_host,
            port=config.flux.remote_port,
            user=config.flux.remote_user,
            password=None,
            password_env=config.flux.remote_password_env,
            baseline_remote_repo_root=Path(config.flux.remote_baseline_repo_root),
            modified_local_repo_root=modified_repo_root,
            remote_work_root=Path(config.flux.remote_work_root),
            local_report_root=config.runtime.lab_root / "reports" / "remote_flux_experiments",
            prompt=prompt,
            steps=flux_request.num_steps,
            width=flux_request.width,
            height=flux_request.height,
            guidance=flux_request.guidance,
            seed=flux_request.seed,
            model_name=flux_request.model_name,
            conda_env=config.flux.remote_conda_env,
            run_flops_eval=not config.flux.skip_flops_eval,
            adopt_run_dir=run_dir,
        )
    except Exception as exc:
        failure_payload = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "request": request_payload,
        }
        write_json(run_dir / "flux_remote_execution.json", failure_payload)
        raise

    write_json(run_dir / "flux_remote_execution.json", payload)
    trace.json_block("Flux remote execution payload", payload)
    return payload


def _evaluate_single_variable_guard(
    *,
    baseline_repo_root: Path,
    modified_repo_root: Path,
) -> dict[str, object]:
    whitelist = [
        "src/flux/modules/cache_functions/*.py",
        "src/flux/ideas/*.py",
        "src/sample.py",
    ]
    max_changed_files = 3
    max_text_changed_lines = 220
    ignored_dir_names = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".idea",
        "outputs",
        "results",
    }
    ignored_suffixes = {".pyc"}

    baseline_files = _collect_file_hashes(
        baseline_repo_root,
        ignored_dir_names=ignored_dir_names,
        ignored_suffixes=ignored_suffixes,
    )
    modified_files = _collect_file_hashes(
        modified_repo_root,
        ignored_dir_names=ignored_dir_names,
        ignored_suffixes=ignored_suffixes,
    )

    all_paths = sorted(set(baseline_files.keys()) | set(modified_files.keys()))
    changes: list[dict[str, object]] = []
    diff_lines: list[str] = []
    total_text_line_changes = 0
    for rel in all_paths:
        base_hash = baseline_files.get(rel)
        mod_hash = modified_files.get(rel)
        if base_hash == mod_hash:
            continue
        if rel not in baseline_files:
            status = "added"
        elif rel not in modified_files:
            status = "deleted"
        else:
            status = "modified"

        entry: dict[str, object] = {"path": rel, "status": status}
        if status == "modified":
            base_path = baseline_repo_root / rel
            mod_path = modified_repo_root / rel
            line_delta = _count_text_line_delta(base_path, mod_path)
            if line_delta is not None:
                entry["text_line_changes"] = line_delta
                total_text_line_changes += line_delta
        changes.append(entry)
        diff_lines.append(f"{status}\t{rel}")

    changed_paths = [str(item["path"]) for item in changes]
    outside_whitelist = [
        path for path in changed_paths
        if not any(fnmatch.fnmatch(path.replace("\\", "/"), pattern) for pattern in whitelist)
    ]

    violations: list[str] = []
    if not baseline_repo_root.exists():
        violations.append(f"baseline_repo_root_not_found: {baseline_repo_root}")
    if not modified_repo_root.exists():
        violations.append(f"modified_repo_root_not_found: {modified_repo_root}")
    if not changed_paths:
        violations.append("no_change_detected_between_baseline_and_modified")
    if len(changed_paths) > max_changed_files:
        violations.append(f"changed_file_count_exceeds_limit: {len(changed_paths)} > {max_changed_files}")
    if outside_whitelist:
        violations.append(f"changed_files_outside_whitelist: {len(outside_whitelist)}")
    if total_text_line_changes > max_text_changed_lines:
        violations.append(f"text_line_changes_exceed_limit: {total_text_line_changes} > {max_text_changed_lines}")

    return {
        "passed": len(violations) == 0,
        "baseline_repo_root": str(baseline_repo_root),
        "modified_repo_root": str(modified_repo_root),
        "constraints": {
            "max_changed_files": max_changed_files,
            "max_text_changed_lines": max_text_changed_lines,
            "whitelist": whitelist,
        },
        "changed_files": changes,
        "changed_file_count": len(changed_paths),
        "text_line_changes": total_text_line_changes,
        "outside_whitelist": outside_whitelist,
        "violations": violations,
        "diff_text": "\n".join(diff_lines) + ("\n" if diff_lines else ""),
    }


def _collect_file_hashes(
    root: Path,
    *,
    ignored_dir_names: set[str],
    ignored_suffixes: set[str],
) -> dict[str, str]:
    if not root.exists():
        return {}
    file_hashes: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        parts = set(rel.parts)
        if parts & ignored_dir_names:
            continue
        if path.suffix.lower() in ignored_suffixes:
            continue
        digest = hashlib.sha1(path.read_bytes()).hexdigest()
        file_hashes[str(rel).replace("\\", "/")] = digest
    return file_hashes


def _count_text_line_delta(base_path: Path, mod_path: Path) -> int | None:
    try:
        base_text = base_path.read_text(encoding="utf-8", errors="ignore")
        mod_text = mod_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    if "\x00" in base_text or "\x00" in mod_text:
        return None
    base_lines = base_text.splitlines()
    mod_lines = mod_text.splitlines()
    added = 0
    deleted = 0
    for line in difflib.ndiff(base_lines, mod_lines):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            deleted += 1
    return added + deleted


def _load_flux_request(path: Path) -> FluxExperimentRequest | None:
    if not path.exists():
        return None
    payload = _load_json(path)
    if not isinstance(payload, dict):
        return None
    return FluxExperimentRequest(**payload)


def _derive_repo_id(repo_root: Path | None, question: str) -> str:
    if repo_root is not None and repo_root.name.strip():
        return _normalize_repo_id(repo_root.name.strip())
    lowered = question.lower()
    if "taylorseer" in lowered and "flux" in lowered:
        return "taylorseer-flux-unbound"
    if "taylorseer" in lowered and any(token in lowered for token in ["dit", "hunyuan", "video"]):
        return "taylorseer-dit-unbound"
    if "taylorseer" in lowered:
        return "taylorseer-unbound"
    return "unknown_repo"


def _normalize_repo_id(value: str) -> str:
    lowered = value.strip().lower()
    if "taylorseer" in lowered and "flux" in lowered:
        return "taylorseer-flux"
    if "taylorseer" in lowered and any(token in lowered for token in ["dit", "hunyuan", "video"]):
        return "taylorseer-dit"
    allowed: list[str] = []
    previous_dash = False
    for ch in lowered:
        if ch.isalnum():
            allowed.append(ch)
            previous_dash = False
            continue
        if previous_dash:
            continue
        allowed.append("-")
        previous_dash = True
    normalized = "".join(allowed).strip("-")
    return normalized or "unknown_repo"


def _augment_question_with_memory(question: str, memory_context: dict[str, object]) -> str:
    repo_memory = memory_context.get("repo_memory", {})
    mechanism_stats = memory_context.get("mechanism_stats", {})
    recent_mechanisms = memory_context.get("recent_mechanisms", [])
    recent_reflections = memory_context.get("recent_reflections", [])
    memory_summary = {
        "repo_memory": {
            "high_leverage_files": repo_memory.get("high_leverage_files", [])[:6] if isinstance(repo_memory, dict) else [],
            "known_metric_paths": repo_memory.get("known_metric_paths", [])[:6] if isinstance(repo_memory, dict) else [],
            "notes": repo_memory.get("notes", [])[:4] if isinstance(repo_memory, dict) else [],
        },
        "mechanism_stats": [
            {
                "mechanism_name": item.get("mechanism_name", ""),
                "idea_type": key,
                "success_count": item.get("success_count", 0),
                "failure_count": item.get("failure_count", 0),
                "last_status": item.get("last_status", ""),
            }
            for key, item in list(mechanism_stats.items())[:4]
            if isinstance(item, dict)
        ] if isinstance(mechanism_stats, dict) else [],
        "recent_mechanisms": [
            {
                "title": item.get("title", ""),
                "mechanism": item.get("mechanism", ""),
                "status": item.get("status", ""),
            }
            for item in recent_mechanisms[:4]
            if isinstance(item, dict)
        ],
        "recent_reflections": [
            {
                "selected_direction": item.get("selected_direction", ""),
                "critic_revised_claim": item.get("critic_revised_claim", ""),
                "blocking_issues": item.get("blocking_issues", [])[:3],
            }
            for item in recent_reflections[:2]
            if isinstance(item, dict)
        ],
    }
    return f"{question}\n\nMemory context:\n{json.dumps(memory_summary, ensure_ascii=False, indent=2)}"


def _build_tot_reflection(
    selected_idea: CandidateIdea,
    selected_reviews: list[Assessment],
    critique: Critique,
) -> dict[str, object]:
    return {
        "selected_idea_id": selected_idea.idea_id,
        "selected_direction": selected_idea.title,
        "core_claim": selected_idea.core_claim,
        "thoughts": [
            {
                "agent_name": review.agent_name,
                "thought_candidates": review.thought_candidates,
                "selected_thought": review.selected_thought,
                "reflection": review.reflection,
            }
            for review in selected_reviews
        ],
        "critic_revised_core_claim": critique.revised_core_claim,
        "critic_revised_minimal_experiment": critique.revised_minimal_experiment,
        "critic_major_weaknesses": critique.major_weaknesses,
        "critic_must_fix": critique.must_fix_before_experiment,
    }


def _build_patch_candidates(
    ideas: list[CandidateIdea],
    assessments: list[Assessment],
    repo_context: RepoContext,
    memory_context: dict[str, object],
) -> list[dict[str, object]]:
    fit_lookup = {item.idea_id: item.fit_score for item in repo_context.idea_repo_fit}
    touchpoint_lookup = {
        item.idea_id: item.candidate_paths
        for item in repo_context.idea_repo_fit
    }
    candidates: list[dict[str, object]] = []
    for idea in ideas:
        reviews = [item for item in assessments if item.idea_id == idea.idea_id]
        mechanism_delta = _avg_any(reviews, ["mechanism_delta", "implementation_leverage"], fallback=0.55)
        implementation_leverage = _avg_any(reviews, ["implementation_leverage", "patch_binding"], fallback=0.55)
        short_run = _avg_any(reviews, ["short_run_decisiveness", "first_signal_speed"], fallback=0.5)
        derivative_risk = _avg_any(reviews, ["derivative_risk", "fake_gain_risk"], fallback=0.4)
        patch_score = max(
            0.0,
            min(
                1.0,
                0.34 * mechanism_delta
                + 0.28 * implementation_leverage
                + 0.18 * short_run
                + 0.12 * fit_lookup.get(idea.idea_id, 0.0)
                - 0.16 * derivative_risk
                + _memory_idea_bonus(idea, memory_context),
            ),
        )
        candidates.append(
            {
                "idea_id": idea.idea_id,
                "title": idea.title,
                "mechanism": idea.mechanism,
                "patch_score": round(patch_score, 3),
                "minimal_test": idea.minimal_test,
                "candidate_paths": touchpoint_lookup.get(idea.idea_id, [])[:6],
                "supporting_paper_ids": list(idea.supporting_paper_ids),
                "open_risks": list(idea.open_risks),
            }
        )
    return sorted(candidates, key=lambda item: item["patch_score"], reverse=True)


def _avg_any(reviews: list[Assessment], keys: list[str], *, fallback: float) -> float:
    values: list[float] = []
    for review in reviews:
        for key in keys:
            if key in review.scores:
                values.append(float(review.scores[key]))
                break
    if not values:
        return fallback
    return sum(values) / len(values)


def _memory_idea_bonus(idea: CandidateIdea, memory_context: dict[str, object]) -> float:
    bonus = 0.0
    repo_memory = memory_context.get("repo_memory", {})
    mechanism_stats = memory_context.get("mechanism_stats", {})
    if isinstance(repo_memory, dict):
        high_leverage_files = [str(item).strip().lower() for item in repo_memory.get("high_leverage_files", [])]
        evidence_links = [str(item).strip().lower() for item in idea.evidence_links]
        if high_leverage_files and any(any(file_hint in link for file_hint in high_leverage_files) for link in evidence_links):
            bonus += 0.06

    if isinstance(mechanism_stats, dict):
        stats = mechanism_stats.get(idea.idea_type) or mechanism_stats.get(idea.idea_id)
        if isinstance(stats, dict):
            success_count = int(stats.get("success_count", 0))
            failure_count = int(stats.get("failure_count", 0))
            bonus += min(0.06, success_count * 0.02)
            bonus -= min(0.06, failure_count * 0.02)

    for item in memory_context.get("recent_mechanisms", []):
        if not isinstance(item, dict):
            continue
        mechanism = str(item.get("mechanism", "")).strip().lower()
        title = str(item.get("title", "")).strip().lower()
        status = str(item.get("status", "")).strip().lower()
        idea_mechanism = idea.mechanism.lower()
        idea_title = idea.title.lower()
        if mechanism and mechanism in idea_mechanism:
            if "complete" in status or "results_ingested" in status:
                bonus += 0.03
            if "aborted" in status:
                bonus -= 0.03
        if title and title in idea_title and "aborted" in status:
            bonus -= 0.04

    for item in memory_context.get("recent_heuristics", []):
        if not isinstance(item, dict):
            continue
        pattern = str(item.get("pattern", "")).strip().lower()
        recommended_action = str(item.get("recommended_action", "")).strip().lower()
        mechanism_text = idea.mechanism.lower()
        if "block" in pattern and "block" in mechanism_text:
            bonus += 0.03
        if "token-level" in pattern and "token" in mechanism_text and "prefer" in recommended_action:
            bonus -= 0.03

    return max(-0.08, min(0.10, bonus))


def _build_evolution_summary(
    *,
    repo_id: str,
    status: str,
    selected_idea: CandidateIdea | None,
    selected_hypothesis: CandidateHypothesis | None,
    critique: Critique | None,
    readiness: ReadinessDecision | None,
    result_ingestion: ResultIngestion | None,
    memory_context_after: dict[str, object],
) -> dict[str, object]:
    return {
        "repo_id": repo_id,
        "status": status,
        "selected_direction": selected_idea.title if selected_idea is not None else "",
        "selected_mechanism": selected_idea.mechanism if selected_idea is not None else "",
        "selected_hypothesis_id": selected_hypothesis.hypothesis_id if selected_hypothesis is not None else "",
        "critic_revised_core_claim": critique.revised_core_claim if critique is not None else "",
        "critic_revised_minimal_experiment": critique.revised_minimal_experiment if critique is not None else "",
        "readiness_summary": readiness.summary if readiness is not None else "",
        "result_summary": result_ingestion.summary if result_ingestion is not None else "",
        "next_action": result_ingestion.next_action if result_ingestion is not None else (critique.recommendation if critique is not None else ""),
        "memory_tail": {
            "recent_mechanisms": memory_context_after.get("recent_mechanisms", []),
            "recent_reflections": memory_context_after.get("recent_reflections", []),
            "recent_heuristics": memory_context_after.get("recent_heuristics", []),
        },
    }





