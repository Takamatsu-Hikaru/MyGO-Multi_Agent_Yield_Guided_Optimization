from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class QueryPlan:
    question: str
    focus: str
    keywords: list[str]
    time_range: str
    mode: str
    retrieval_constraints: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawPaper:
    paper_id: str
    title: str
    abstract: str
    year: int | None
    venue: str
    url: str
    citation_count: int | None = None
    candidate_benchmarks: list[str] = field(default_factory=list)
    candidate_baselines: list[str] = field(default_factory=list)
    source: str = ""
    retrieval_query: str = ""
    retrieval_reason: str = ""
    relevance_score: float = 0.0
    paper_role: str = "domain_core"
    evidence_tier: str = "L1_ABSTRACT_ONLY"
    paper_state: str = "retrieved"
    state_reason: str = ""
    domain_relevance_label: str = "unclassified"
    constraint_flags: list[str] = field(default_factory=list)
    field_completeness_score: float = 0.0


@dataclass
class EvidenceSpan:
    source_paper_id: str
    field_name: str
    snippet: str


@dataclass
class PaperRecord:
    paper_id: str
    title: str
    task: str
    benchmark_dataset: list[str]
    metric: list[str]
    baseline: list[str]
    claimed_gain: str
    method_design: str
    trick_signals: list[str]
    fairness_risk: str
    limitation: list[str]
    missing_evaluation: list[str]
    novelty_related_work: list[str]
    reusable_design_idea: list[str]
    evidence_spans: list[EvidenceSpan]
    confidence: float
    evidence_tier: str = "L1_ABSTRACT_ONLY"
    paper_state: str = "retrieved"
    state_reason: str = ""
    domain_relevance_label: str = "unclassified"
    constraint_flags: list[str] = field(default_factory=list)
    field_completeness_score: float = 0.0


@dataclass
class Assessment:
    agent_name: str
    idea_id: str = ""
    summary: str = ""
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    reusable_design_idea: list[str] = field(default_factory=list)
    transferable_setting: list[str] = field(default_factory=list)
    followup_opportunity: list[str] = field(default_factory=list)
    thought_candidates: list[str] = field(default_factory=list)
    selected_thought: str = ""
    reflection: str = ""


@dataclass
class CandidateIdea:
    idea_id: str
    parent_idea_id: str | None
    idea_type: str
    title: str
    core_claim: str
    mechanism: str
    target_setting: str
    supporting_paper_ids: list[str] = field(default_factory=list)
    counterevidence_paper_ids: list[str] = field(default_factory=list)
    why_novel: str = ""
    why_now: str = ""
    expected_value: str = ""
    minimal_test: str = ""
    open_risks: list[str] = field(default_factory=list)
    status: str = "new"
    scores: dict[str, float] = field(default_factory=dict)
    natural_language_summary: dict[str, str] = field(default_factory=dict)
    evidence_links: list[str] = field(default_factory=list)


@dataclass
class IdeaLoopEntry:
    idea_id: str
    round_index: int
    decision: str
    reason: str
    spawned_ideas: list[str] = field(default_factory=list)


@dataclass
class ReadinessDecision:
    idea_id: str
    ready_for_planning: bool
    benchmark_defined: bool
    baseline_defined: bool
    metric_defined: bool
    minimal_test_defined: bool
    supporting_evidence_sufficient: bool
    repo_binding_possible: bool
    protocol_readiness_score: float
    next_action: str
    summary: str
    blocking_issues: list[str] = field(default_factory=list)
    scientific_readiness_score: float = 0.0
    execution_readiness_score: float = 0.0


@dataclass
class LiteratureCheckpoint:
    checkpoint_id: str
    stage: str
    status: str
    required: bool
    summary: str
    questions: list[str] = field(default_factory=list)
    recommended_action: str = ""
    context_files: list[str] = field(default_factory=list)
    selected_domain_paper_ids: list[str] = field(default_factory=list)
    selected_inspiration_paper_ids: list[str] = field(default_factory=list)
    pinned_paper_ids: list[str] = field(default_factory=list)
    dropped_paper_ids: list[str] = field(default_factory=list)
    manual_papers: list[dict[str, Any]] = field(default_factory=list)
    user_notes: str = ""


@dataclass
class IdeaCheckpoint:
    checkpoint_id: str
    stage: str
    status: str
    required: bool
    summary: str
    questions: list[str] = field(default_factory=list)
    recommended_action: str = ""
    context_files: list[str] = field(default_factory=list)
    selected_idea_ids: list[str] = field(default_factory=list)
    pinned_idea_ids: list[str] = field(default_factory=list)
    dropped_idea_ids: list[str] = field(default_factory=list)
    user_constraints: list[str] = field(default_factory=list)
    user_notes: str = ""


@dataclass
class CodeLocation:
    path: str
    kind: str
    symbol: str = ""
    evidence: str = ""
    line_hint: str = ""
    context_snippet: str = ""
    relevance_score: float = 0.0


@dataclass
class IdeaRepoFit:
    idea_id: str
    title: str
    fit_score: float
    implementation_leverage: str
    fast_signal_path: str
    blocking_issues: list[str] = field(default_factory=list)
    candidate_paths: list[str] = field(default_factory=list)


@dataclass
class RepoContextRequest:
    repo_root: str
    focus_idea_ids: list[str] = field(default_factory=list)
    user_hints: list[str] = field(default_factory=list)
    known_entrypoints: list[str] = field(default_factory=list)


@dataclass
class RepoContext:
    repo_root: str
    status: str
    repo_summary: str
    entrypoints: list[CodeLocation] = field(default_factory=list)
    candidate_patch_sites: list[CodeLocation] = field(default_factory=list)
    existing_cache_related_code: list[CodeLocation] = field(default_factory=list)
    available_metrics: list[str] = field(default_factory=list)
    baseline_commands: list[str] = field(default_factory=list)
    code_reading_summary: list[str] = field(default_factory=list)
    call_chain_summaries: list[str] = field(default_factory=list)
    baseline_path_summary: list[str] = field(default_factory=list)
    idea_repo_fit: list[IdeaRepoFit] = field(default_factory=list)
    recommended_idea_id: str = ""
    recommended_minimal_experiment: str = ""
    overall_risk: str = "unknown"
    notes: list[str] = field(default_factory=list)


@dataclass
class HumanCheckpoint:
    checkpoint_id: str
    stage: str
    status: str
    required: bool
    summary: str
    questions: list[str] = field(default_factory=list)
    recommended_action: str = ""
    context_files: list[str] = field(default_factory=list)


@dataclass
class ValidationCheckpoint:
    checkpoint_id: str
    stage: str
    status: str
    required: bool
    summary: str
    questions: list[str] = field(default_factory=list)
    recommended_action: str = ""
    context_files: list[str] = field(default_factory=list)
    user_notes: str = ""


@dataclass
class CandidateHypothesis:
    hypothesis_id: str
    source_idea_id: str
    observed_pattern: str
    core_claim: str
    why_it_matters: str
    supporting_evidence: list[str]
    novelty_risk: str
    exploit_risk: str
    scientific_taste_score: float
    feasibility: str
    minimal_experiment: str
    reusable_design_idea: list[str] = field(default_factory=list)


@dataclass
class Critique:
    overall_recommendation: str
    novelty_assessment: str
    derivative_risk: str
    evidence_sufficiency: str
    evidence_grounding: str
    novelty_risk: str
    specificity: str
    research_value: str
    benchmark_exploit_risk: str
    execution_feasibility: str
    recommendation: str
    novelty_score: float = 0.0
    derivative_score: float = 0.0
    evidence_score: float = 0.0
    exploit_score: float = 0.0
    execution_score: float = 0.0
    verdict_confidence: float = 0.0
    major_weaknesses: list[str] = field(default_factory=list)
    must_fix_before_experiment: list[str] = field(default_factory=list)
    revision_plan: list[str] = field(default_factory=list)
    revised_core_claim: str = ""
    revised_minimal_experiment: str = ""
    can_enter_planning: bool = False
    reflection: str = ""


@dataclass
class ExperimentSpec:
    hypothesis_id: str
    research_question: str
    target_claim: str
    task: str
    benchmark: str
    metric: str
    baseline_method: str
    candidate_method_change: str
    reusable_design_idea: list[str]
    minimal_validation: str
    success_criterion: str
    compute_budget: str
    risk_level: str
    fairness_protocol: list[str] = field(default_factory=list)


@dataclass
class RepoMatch:
    repo_url: str
    repo_name: str
    supported_task: str
    supported_benchmark: str
    baseline_available: str
    train_entry: str
    eval_entry: str
    config_style: str
    modification_risk: str
    notes: str
    local_repo_path: str = ""
    script_hints: list[str] = field(default_factory=list)
    execution_profile: str = "generic"


@dataclass
class EditPlan:
    target_files: list[str]
    intended_change: str
    change_type: str
    risk_level: str
    rollback_hint: str


@dataclass
class RunPlan:
    baseline_run: str
    modified_run: str
    optional_ablation: str
    dataset_split: str
    metric_to_watch: str
    expected_signal: str
    max_hours: int
    max_gpus: int
    stop_conditions: list[str]


@dataclass
class ExperimentPlan:
    spec: ExperimentSpec
    repo_match: RepoMatch
    edit_plan: EditPlan
    run_plan: RunPlan


@dataclass
class ExperimentWorkspace:
    experiment_id: str
    scouting_run_dir: str
    hypothesis_id: str
    root_dir: str
    repo_cache_dir: str
    worktree_dir: str
    patches_dir: str
    run_dir: str
    reports_dir: str
    scripts_dir: str
    plan_path: str
    manifest_path: str
    repo_manifest_path: str
    backend_request_path: str


@dataclass
class ExperimentBackendRequest:
    backend: str
    submit_mode: str
    workspace_dir: str
    prepare_script: str
    baseline_script: str
    modified_script: str
    eval_script: str
    resources: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class SSHRemoteRequest:
    host: str = ""
    port: int = 22
    user: str = "root"
    remote_workdir: str = ""
    local_run_dir: str = ""
    local_reports_dir: str = ""
    session_name: str = ""
    password_env: str = ""
    ssh_prefix: str = ""
    prepare_command: str = ""
    baseline_command: str = ""
    modified_command: str = ""
    eval_command: str = ""
    sync_command: str = ""
    status_command: str = ""
    fetch_command: str = ""
    sync_command_with_password: str = ""
    prepare_command_with_password: str = ""
    baseline_command_with_password: str = ""
    modified_command_with_password: str = ""
    eval_command_with_password: str = ""
    status_command_with_password: str = ""
    fetch_command_with_password: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class ExperimentReport:
    experiment_id: str
    hypothesis_id: str
    status: str
    baseline_result: str
    modified_result: str
    delta: str
    supports_hypothesis: str
    failure_type: str
    evidence_strength: str
    next_action: str
    notes: list[str] = field(default_factory=list)


@dataclass
class ExperimentValidation:
    experiment_id: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_files: list[str] = field(default_factory=list)


@dataclass
class PatchExecution:
    experiment_id: str
    status: str
    target_files: list[str] = field(default_factory=list)
    applied_files: list[str] = field(default_factory=list)
    backup_files: list[str] = field(default_factory=list)
    diff_path: str = ""
    summary: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class ShortEvalResult:
    experiment_id: str
    status: str
    checks_run: list[str] = field(default_factory=list)
    passed_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    summary: str = ""
    next_action: str = ""


@dataclass
class EvalSurvivorSelection:
    experiment_id: str
    verdict: str
    reason: str
    positive_signals: list[str] = field(default_factory=list)
    blocking_issues: list[str] = field(default_factory=list)
    recommended_next_step: str = ""


@dataclass
class ResultIngestion:
    experiment_id: str
    status: str
    metric_sources: list[str] = field(default_factory=list)
    parsed_metrics: dict[str, str] = field(default_factory=dict)
    summary: str = ""
    next_action: str = ""


@dataclass
class FluxExperimentRequest:
    enabled: bool
    summary: str
    confidence: float
    source_repo_path: str
    target_repo_dirname: str
    model_name: str
    width: int
    height: int
    num_steps: int
    guidance: float
    batch_size: int
    num_images_per_prompt: int
    seed: int
    prompt_items: list[str]
    evaluation_mode: str
    quality_scoring_status: str
    efficiency_metric: str
    hf_token_env: str
    remote_weights_root: str
    baseline_entry: str
    modified_entry: str
    eval_entry: str
    thought_candidates: list[str] = field(default_factory=list)
    selected_thought: str = ""
    reflection: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class StageContract:
    stage_id: str
    input_files: list[str]
    output_files: list[str]
    dod: str
    error_code: str


def to_plain_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, list):
        return [to_plain_dict(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_plain_dict(item) for key, item in value.items()}
    return value
