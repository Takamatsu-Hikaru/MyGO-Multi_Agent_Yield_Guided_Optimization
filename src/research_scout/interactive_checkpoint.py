from __future__ import annotations

import json
from pathlib import Path

from research_scout.manual_papers import sanitize_manual_paper_payload, summarize_manual_papers
from research_scout.manual_papers import manual_payload_to_raw_paper
from research_scout.models import Assessment, CandidateIdea, IdeaCheckpoint, LiteratureCheckpoint, RawPaper, ValidationCheckpoint, to_plain_dict
from research_scout.utils import write_json


def run_literature_checkpoint_dialog(
    run_dir: Path,
    checkpoint: LiteratureCheckpoint,
    core_papers: list[RawPaper],
    inspiration_papers: list[RawPaper],
    *,
    question: str,
) -> LiteratureCheckpoint:
    print("[MYGO] Literature checkpoint reached")
    print("Reason: retrieval needs human curation before extraction.")
    print()
    print("Research question:")
    print(question.strip() or "(empty)")
    print()
    _print_questions(checkpoint)
    print()
    _print_help()

    domain_lookup = {paper.paper_id: paper for paper in core_papers}
    inspiration_lookup = {paper.paper_id: paper for paper in inspiration_papers}
    domain_index = {f"d{index}": paper.paper_id for index, paper in enumerate(core_papers, start=1)}
    inspiration_index = {f"i{index}": paper.paper_id for index, paper in enumerate(inspiration_papers, start=1)}
    manual_index = _build_manual_index(checkpoint.manual_papers)

    while True:
        print()
        _print_status(checkpoint, core_papers, inspiration_papers)
        raw = input("checkpoint> ").strip()
        if not raw:
            continue

        command, _, remainder = raw.partition(" ")
        command = command.lower()
        remainder = remainder.strip()

        if command == "help":
            _print_help()
            continue
        if command == "list":
            _print_papers("Domain-core papers", core_papers, checkpoint.selected_domain_paper_ids, checkpoint.pinned_paper_ids, checkpoint.dropped_paper_ids, prefix="D")
            print()
            _print_papers("Inspiration papers", inspiration_papers, checkpoint.selected_inspiration_paper_ids, checkpoint.pinned_paper_ids, checkpoint.dropped_paper_ids, prefix="I")
            if checkpoint.manual_papers:
                print()
                _print_manual_papers(checkpoint.manual_papers)
            continue
        if command == "questions":
            _print_questions(checkpoint)
            continue
        if command == "status":
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            continue
        if command == "show":
            resolved = _resolve_literature_ref(remainder, domain_index, inspiration_index, manual_index)
            if resolved is None:
                print("Unknown paper reference.")
                continue
            kind, paper_id = resolved
            paper = domain_lookup.get(paper_id) or inspiration_lookup.get(paper_id)
            if paper is None and kind == "manual":
                manual_payload = _find_manual_paper(checkpoint.manual_papers, paper_id)
                if manual_payload is not None:
                    paper = manual_payload_to_raw_paper(manual_payload, index=1)
            if paper is None:
                print("Paper not found.")
                continue
            _show_paper(paper)
            continue
        if command == "route":
            refs, target = _parse_route_command(remainder)
            resolved = _resolve_many_literature_refs(refs, domain_index, inspiration_index, manual_index)
            if not resolved or target not in {"domain_core", "inspiration", "rejected"}:
                print("Usage: route D1 I2 M1 domain_core|inspiration|rejected")
                continue
            changed = _apply_literature_route(checkpoint, resolved, target)
            manual_index = _build_manual_index(checkpoint.manual_papers)
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print(f"Updated {changed} paper(s) -> {target}.")
            continue
        if command == "drop":
            resolved = _resolve_many_literature_refs(remainder, domain_index, inspiration_index, manual_index)
            if not resolved:
                print("No valid paper references.")
                continue
            changed = _apply_literature_route(checkpoint, resolved, "rejected")
            manual_index = _build_manual_index(checkpoint.manual_papers)
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print(f"Dropped {changed} paper(s).")
            continue
        if command == "pin":
            ids = _resolve_many_ids(remainder, domain_index, inspiration_index, manual_index)
            if not ids:
                print("No valid paper references.")
                continue
            checkpoint.pinned_paper_ids = _merge_unique(checkpoint.pinned_paper_ids, ids)
            checkpoint.dropped_paper_ids = [paper_id for paper_id in checkpoint.dropped_paper_ids if paper_id not in ids]
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print(f"Pinned {len(ids)} paper(s).")
            continue
        if command == "move":
            resolved = _resolve_many_literature_refs(remainder, domain_index, inspiration_index, manual_index)
            if not resolved:
                print("No valid paper references.")
                continue
            changed = _apply_literature_route(checkpoint, resolved, "inspiration")
            manual_index = _build_manual_index(checkpoint.manual_papers)
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print(f"Moved {changed} paper(s) to inspiration.")
            continue
        if command == "keep":
            resolved = _resolve_many_literature_refs(remainder, domain_index, inspiration_index, manual_index)
            if not resolved:
                print("No valid paper references.")
                continue
            changed = _apply_literature_keep(checkpoint, resolved)
            manual_index = _build_manual_index(checkpoint.manual_papers)
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print(f"Kept {changed} paper(s).")
            continue
        if command == "note":
            checkpoint.user_notes = remainder
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print("User note updated.")
            continue
        if command == "addjson":
            manual_paper = _parse_manual_json(remainder)
            if manual_paper is None:
                print("Manual paper payload is invalid.")
                continue
            checkpoint.manual_papers.append(manual_paper)
            manual_index = _build_manual_index(checkpoint.manual_papers)
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print("Manual paper added.")
            continue
        if command == "add":
            manual_paper = _prompt_manual_paper()
            if manual_paper is None:
                print("Manual paper cancelled.")
                continue
            checkpoint.manual_papers.append(sanitize_manual_paper_payload(manual_paper))
            manual_index = _build_manual_index(checkpoint.manual_papers)
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print("Manual paper added.")
            continue
        if command == "approve":
            checkpoint.status = "approved"
            checkpoint.summary = "Literature checkpoint approved in interactive mode."
            checkpoint.recommended_action = "Continuing to extraction with the curated literature set."
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print("Checkpoint approved. Continuing pipeline.")
            return checkpoint
        if command == "reject":
            checkpoint.status = "rejected"
            checkpoint.summary = "Literature checkpoint rejected in interactive mode."
            checkpoint.recommended_action = "Revise the retrieval scope or curation decisions before retrying."
            _persist_checkpoint(path=run_dir / "literature_checkpoint.json", checkpoint=checkpoint)
            print("Checkpoint rejected. Pipeline will stop.")
            return checkpoint

        print("Unknown command. Type `help`.")


def run_idea_checkpoint_dialog(
    run_dir: Path,
    checkpoint: IdeaCheckpoint,
    ideas: list[CandidateIdea],
    assessments: list[Assessment],
    *,
    question: str,
) -> IdeaCheckpoint:
    print("[MYGO] Idea checkpoint reached")
    print("Reason: candidate ideas need human compression before hypothesis selection.")
    print()
    print("Research question:")
    print(question.strip() or "(empty)")
    print()
    _print_idea_questions(checkpoint)
    print()
    _print_idea_help()

    idea_lookup = {idea.idea_id: idea for idea in ideas}
    idea_index = {f"i{index}": idea.idea_id for index, idea in enumerate(ideas, start=1)}
    review_lookup: dict[str, list[Assessment]] = {}
    for item in assessments:
        review_lookup.setdefault(item.idea_id, []).append(item)

    while True:
        print()
        _print_idea_status(checkpoint, ideas)
        raw = input("idea> ").strip()
        if not raw:
            continue

        command, _, remainder = raw.partition(" ")
        command = command.lower()
        remainder = remainder.strip()

        if command == "help":
            _print_idea_help()
            continue
        if command == "list":
            _print_ideas(ideas, checkpoint)
            continue
        if command == "questions":
            _print_idea_questions(checkpoint)
            continue
        if command == "status":
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            continue
        if command == "show":
            idea_id = _resolve_ref(remainder, idea_index, {})
            if not idea_id or idea_id not in idea_lookup:
                print("Unknown idea reference.")
                continue
            _show_idea(idea_lookup[idea_id], review_lookup.get(idea_id, []))
            continue
        if command == "drop":
            ids = _resolve_many_refs(remainder, idea_index)
            if not ids:
                print("No valid idea references.")
                continue
            checkpoint.dropped_idea_ids = _merge_unique(checkpoint.dropped_idea_ids, ids)
            checkpoint.selected_idea_ids = [idea_id for idea_id in checkpoint.selected_idea_ids if idea_id not in ids]
            checkpoint.pinned_idea_ids = [idea_id for idea_id in checkpoint.pinned_idea_ids if idea_id not in ids]
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            print(f"Dropped {len(ids)} idea(s).")
            continue
        if command == "pin":
            ids = _resolve_many_refs(remainder, idea_index)
            if not ids:
                print("No valid idea references.")
                continue
            checkpoint.pinned_idea_ids = _merge_unique(checkpoint.pinned_idea_ids, ids)
            checkpoint.selected_idea_ids = _ensure_selected(checkpoint.selected_idea_ids, ids)
            checkpoint.dropped_idea_ids = [idea_id for idea_id in checkpoint.dropped_idea_ids if idea_id not in ids]
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            print(f"Pinned {len(ids)} idea(s).")
            continue
        if command == "keep":
            ids = _resolve_many_refs(remainder, idea_index)
            if not ids:
                print("No valid idea references.")
                continue
            checkpoint.selected_idea_ids = _ensure_selected(checkpoint.selected_idea_ids, ids)
            checkpoint.dropped_idea_ids = [idea_id for idea_id in checkpoint.dropped_idea_ids if idea_id not in ids]
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            print(f"Kept {len(ids)} idea(s).")
            continue
        if command == "constraint":
            if remainder:
                checkpoint.user_constraints.append(remainder)
                _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
                print("Constraint added.")
            else:
                print("Constraint text is empty.")
            continue
        if command == "note":
            checkpoint.user_notes = remainder
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            print("User note updated.")
            continue
        if command == "approve":
            checkpoint.status = "approved"
            checkpoint.summary = "Idea checkpoint approved in interactive mode."
            checkpoint.recommended_action = "Continuing to debate and hypothesis compression with curated ideas."
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            print("Checkpoint approved. Continuing pipeline.")
            return checkpoint
        if command == "reject":
            checkpoint.status = "rejected"
            checkpoint.summary = "Idea checkpoint rejected in interactive mode."
            checkpoint.recommended_action = "Revise the idea shortlist or constraints before retrying."
            _persist_checkpoint(path=run_dir / "idea_checkpoint.json", checkpoint=checkpoint)
            print("Checkpoint rejected. Pipeline will stop.")
            return checkpoint

        print("Unknown command. Type `help`.")


def _print_help() -> None:
    print("Commands:")
    print("  list                  Show domain-core and inspiration papers")
    print("  show D1|I1|M1         Show one paper in detail")
    print("  drop D2 I1 M1         Mark papers as rejected")
    print("  pin D1 I2 M1          Pin papers")
    print("  move D4 M1            Route papers to inspiration")
    print("  keep D6 I2 M1         Keep a paper in its current active bucket")
    print("  route D1 domain_core  Route papers to domain_core/inspiration/rejected")
    print("  addjson <json>        Add one manual paper in a single command")
    print("  add                   Add one manual paper")
    print("  note <text>           Attach a user note")
    print("  questions             Show the AI questions again")
    print("  status                Show current curation state")
    print("  approve               Approve and continue")
    print("  reject                Reject and stop")
    print("  help                  Show this help")


def run_validator_checkpoint_dialog(
    run_dir: Path,
    checkpoint: ValidationCheckpoint,
    validator_result: dict[str, object],
    *,
    question: str,
) -> ValidationCheckpoint:
    print("[MYGO] Validator checkpoint reached")
    print("Reason: validator warnings require human review before idea synthesis can continue.")
    print()
    print("Research question:")
    print(question.strip() or "(empty)")
    print()
    _print_validator_help()

    while True:
        print()
        _print_validator_status(checkpoint, validator_result)
        raw = input("validator> ").strip()
        if not raw:
            continue
        command, _, remainder = raw.partition(" ")
        command = command.lower()
        remainder = remainder.strip()

        if command == "help":
            _print_validator_help()
            continue
        if command == "issues":
            _print_validator_issues(validator_result)
            continue
        if command == "status":
            _persist_checkpoint(path=run_dir / "validator_checkpoint.json", checkpoint=checkpoint)
            continue
        if command == "note":
            checkpoint.user_notes = remainder
            _persist_checkpoint(path=run_dir / "validator_checkpoint.json", checkpoint=checkpoint)
            print("User note updated.")
            continue
        if command == "approve":
            checkpoint.status = "approved"
            checkpoint.summary = "Validator checkpoint approved in interactive mode."
            checkpoint.recommended_action = "Continue with downgraded confidence and recorded validator warnings."
            _persist_checkpoint(path=run_dir / "validator_checkpoint.json", checkpoint=checkpoint)
            print("Checkpoint approved. Continuing pipeline.")
            return checkpoint
        if command == "reject":
            checkpoint.status = "rejected"
            checkpoint.summary = "Validator checkpoint rejected in interactive mode."
            checkpoint.recommended_action = "Revise inputs or validator policy before retrying."
            _persist_checkpoint(path=run_dir / "validator_checkpoint.json", checkpoint=checkpoint)
            print("Checkpoint rejected. Pipeline will stop.")
            return checkpoint

        print("Unknown command. Type `help`.")


def _print_validator_help() -> None:
    print("Commands:")
    print("  issues                Show validator issues")
    print("  note <text>           Attach a user note")
    print("  status                Show validator checkpoint state")
    print("  approve               Accept warnings and continue")
    print("  reject                Stop and keep the run blocked")
    print("  help                  Show this help")


def _print_validator_status(checkpoint: ValidationCheckpoint, validator_result: dict[str, object]) -> None:
    issues = validator_result.get("issues", []) if isinstance(validator_result, dict) else []
    print(f"Status: {checkpoint.status}")
    print(f"Validator issues: {len(issues)}")
    if checkpoint.user_notes:
        print(f"User note: {checkpoint.user_notes}")


def _print_validator_issues(validator_result: dict[str, object]) -> None:
    issues = validator_result.get("issues", []) if isinstance(validator_result, dict) else []
    if not issues:
        print("No validator issues.")
        return
    print("Validator issues")
    for item in issues:
        severity = item.get("severity", "unknown") if isinstance(item, dict) else "unknown"
        code = item.get("code", "unknown") if isinstance(item, dict) else "unknown"
        message = item.get("message", "") if isinstance(item, dict) else str(item)
        print(f"  - [{severity}] {code}: {message}")


def _print_idea_help() -> None:
    print("Commands:")
    print("  list                  Show candidate ideas")
    print("  show I1               Show one idea in detail")
    print("  drop I2 I5            Drop ideas")
    print("  pin I1 I3             Pin ideas")
    print("  keep I4               Ensure an idea stays selected")
    print("  constraint <text>     Add one user constraint")
    print("  note <text>           Attach a user note")
    print("  questions             Show the AI questions again")
    print("  status                Show current curation state")
    print("  approve               Approve and continue")
    print("  reject                Reject and stop")
    print("  help                  Show this help")


def _print_idea_questions(checkpoint: IdeaCheckpoint) -> None:
    print("AI questions:")
    for index, question in enumerate(checkpoint.questions, start=1):
        print(f"  {index}. {question}")


def _print_idea_status(checkpoint: IdeaCheckpoint, ideas: list[CandidateIdea]) -> None:
    print(f"Status: {checkpoint.status}")
    print(f"Ideas selected: {len(checkpoint.selected_idea_ids)}/{len(ideas)}")
    print(f"Pinned: {len(checkpoint.pinned_idea_ids)} | Dropped: {len(checkpoint.dropped_idea_ids)} | Constraints: {len(checkpoint.user_constraints)}")
    if checkpoint.user_notes:
        print(f"User note: {checkpoint.user_notes}")


def _print_ideas(ideas: list[CandidateIdea], checkpoint: IdeaCheckpoint) -> None:
    print("Candidate ideas")
    selected = set(checkpoint.selected_idea_ids)
    pinned = set(checkpoint.pinned_idea_ids)
    dropped = set(checkpoint.dropped_idea_ids)
    for index, idea in enumerate(ideas, start=1):
        flags: list[str] = []
        if idea.idea_id in selected:
            flags.append("selected")
        if idea.idea_id in pinned:
            flags.append("pinned")
        if idea.idea_id in dropped:
            flags.append("dropped")
        suffix = f" [{' | '.join(flags)}]" if flags else ""
        print(f"  I{index}: {idea.title}{suffix}")


def _show_idea(idea: CandidateIdea, reviews: list[Assessment]) -> None:
    print(f"Title: {idea.title}")
    print(f"ID: {idea.idea_id}")
    print(f"Type: {idea.idea_type}")
    print(f"Core claim: {idea.core_claim}")
    print(f"Minimal test: {idea.minimal_test or '(empty)'}")
    if idea.open_risks:
        print("Open risks:")
        for item in idea.open_risks:
            print(f"  - {item}")
    if reviews:
        print("Specialist signals:")
        for review in reviews[:4]:
            print(f"  - {review.agent_name}: conf={review.confidence:.2f} | {review.summary}")


def _print_questions(checkpoint: LiteratureCheckpoint) -> None:
    print("AI questions:")
    for index, question in enumerate(checkpoint.questions, start=1):
        print(f"  {index}. {question}")


def _print_status(checkpoint: LiteratureCheckpoint, core_papers: list[RawPaper], inspiration_papers: list[RawPaper]) -> None:
    domain_selected = len(checkpoint.selected_domain_paper_ids)
    inspiration_selected = len(checkpoint.selected_inspiration_paper_ids)
    print(f"Status: {checkpoint.status}")
    print(f"Domain-core selected: {domain_selected}/{len(core_papers)}")
    print(f"Inspiration selected: {inspiration_selected}/{len(inspiration_papers)}")
    print(f"Pinned: {len(checkpoint.pinned_paper_ids)} | Dropped: {len(checkpoint.dropped_paper_ids)} | Manual: {len(checkpoint.manual_papers)}")
    if checkpoint.user_notes:
        print(f"User note: {checkpoint.user_notes}")


def _print_papers(
    title: str,
    papers: list[RawPaper],
    selected_ids: list[str],
    pinned_ids: list[str],
    dropped_ids: list[str],
    *,
    prefix: str,
) -> None:
    print(title)
    selected = set(selected_ids)
    pinned = set(pinned_ids)
    dropped = set(dropped_ids)
    for index, paper in enumerate(papers, start=1):
        flags: list[str] = []
        if paper.paper_id in selected:
            flags.append("selected")
        if paper.paper_id in pinned:
            flags.append("pinned")
        if paper.paper_id in dropped:
            flags.append("dropped")
        suffix = f" [{' | '.join(flags)}]" if flags else ""
        print(f"  {prefix}{index}: {paper.title}{suffix}")


def _print_manual_papers(manual_papers: list[dict[str, object]]) -> None:
    print("Manual papers")
    for index, line in enumerate(summarize_manual_papers(manual_papers), start=1):
        print(f"  M{index}: {line}")


def _show_paper(paper: RawPaper) -> None:
    print(f"Title: {paper.title}")
    print(f"ID: {paper.paper_id}")
    print(f"Year: {paper.year}")
    print(f"Venue: {paper.venue}")
    print(f"Role: {paper.paper_role}")
    if paper.url:
        print(f"URL: {paper.url}")
    print("Abstract:")
    print(paper.abstract or "(empty)")


def _resolve_many_refs(raw: str, lookup: dict[str, str]) -> list[str]:
    refs = [item.strip().lower() for item in raw.replace(",", " ").split() if item.strip()]
    resolved = [lookup[item] for item in refs if item in lookup]
    return _merge_unique([], resolved)


def _resolve_ref(raw: str, domain_index: dict[str, str], inspiration_index: dict[str, str]) -> str:
    ref = raw.strip().lower()
    if ref in domain_index:
        return domain_index[ref]
    if ref in inspiration_index:
        return inspiration_index[ref]
    return ""


def _build_manual_index(manual_papers: list[dict[str, object]]) -> dict[str, str]:
    return {
        f"m{index}": str(payload.get("paper_id", "")).strip()
        for index, payload in enumerate(manual_papers, start=1)
        if str(payload.get("paper_id", "")).strip()
    }


def _resolve_literature_ref(
    raw: str,
    domain_index: dict[str, str],
    inspiration_index: dict[str, str],
    manual_index: dict[str, str],
) -> tuple[str, str] | None:
    ref = raw.strip().lower()
    if ref in domain_index:
        return ("domain", domain_index[ref])
    if ref in inspiration_index:
        return ("inspiration", inspiration_index[ref])
    if ref in manual_index:
        return ("manual", manual_index[ref])
    return None


def _resolve_many_literature_refs(
    raw: str,
    domain_index: dict[str, str],
    inspiration_index: dict[str, str],
    manual_index: dict[str, str],
) -> list[tuple[str, str]]:
    refs = [item.strip().lower() for item in raw.replace(",", " ").split() if item.strip()]
    resolved: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ref in refs:
        item = _resolve_literature_ref(ref, domain_index, inspiration_index, manual_index)
        if item is None or item in seen:
            continue
        resolved.append(item)
        seen.add(item)
    return resolved


def _resolve_many_ids(
    raw: str,
    domain_index: dict[str, str],
    inspiration_index: dict[str, str],
    manual_index: dict[str, str],
) -> list[str]:
    return _merge_unique([], [paper_id for _, paper_id in _resolve_many_literature_refs(raw, domain_index, inspiration_index, manual_index)])


def _parse_route_command(raw: str) -> tuple[str, str]:
    tokens = [item.strip() for item in raw.replace(",", " ").split() if item.strip()]
    if len(tokens) < 2:
        return "", ""
    return " ".join(tokens[:-1]), tokens[-1].lower()


def _apply_literature_keep(checkpoint: LiteratureCheckpoint, resolved: list[tuple[str, str]]) -> int:
    changed = 0
    for kind, paper_id in resolved:
        if kind == "domain":
            checkpoint.selected_domain_paper_ids = _ensure_selected(checkpoint.selected_domain_paper_ids, [paper_id])
            checkpoint.selected_inspiration_paper_ids = [item for item in checkpoint.selected_inspiration_paper_ids if item != paper_id]
            checkpoint.dropped_paper_ids = [item for item in checkpoint.dropped_paper_ids if item != paper_id]
            changed += 1
        elif kind == "inspiration":
            checkpoint.selected_inspiration_paper_ids = _ensure_selected(checkpoint.selected_inspiration_paper_ids, [paper_id])
            checkpoint.selected_domain_paper_ids = [item for item in checkpoint.selected_domain_paper_ids if item != paper_id]
            checkpoint.dropped_paper_ids = [item for item in checkpoint.dropped_paper_ids if item != paper_id]
            changed += 1
        else:
            payload = _find_manual_paper(checkpoint.manual_papers, paper_id)
            if payload is None:
                continue
            bucket = str(payload.get("manual_bucket", payload.get("paper_role", "domain_core"))).strip().lower()
            target = "inspiration" if bucket == "inspiration" else "domain_core"
            _set_manual_bucket(payload, target)
            changed += 1
    return changed


def _apply_literature_route(checkpoint: LiteratureCheckpoint, resolved: list[tuple[str, str]], target: str) -> int:
    changed = 0
    for kind, paper_id in resolved:
        if kind == "manual":
            payload = _find_manual_paper(checkpoint.manual_papers, paper_id)
            if payload is None:
                continue
            _set_manual_bucket(payload, target)
            changed += 1
            continue
        checkpoint.selected_domain_paper_ids = [item for item in checkpoint.selected_domain_paper_ids if item != paper_id]
        checkpoint.selected_inspiration_paper_ids = [item for item in checkpoint.selected_inspiration_paper_ids if item != paper_id]
        checkpoint.dropped_paper_ids = [item for item in checkpoint.dropped_paper_ids if item != paper_id]
        if target == "domain_core":
            checkpoint.selected_domain_paper_ids = _ensure_selected(checkpoint.selected_domain_paper_ids, [paper_id])
        elif target == "inspiration":
            checkpoint.selected_inspiration_paper_ids = _ensure_selected(checkpoint.selected_inspiration_paper_ids, [paper_id])
            checkpoint.pinned_paper_ids = [item for item in checkpoint.pinned_paper_ids if item != paper_id]
        else:
            checkpoint.dropped_paper_ids = _merge_unique(checkpoint.dropped_paper_ids, [paper_id])
            checkpoint.pinned_paper_ids = [item for item in checkpoint.pinned_paper_ids if item != paper_id]
        changed += 1
    return changed


def _find_manual_paper(manual_papers: list[dict[str, object]], paper_id: str) -> dict[str, object] | None:
    for payload in manual_papers:
        if str(payload.get("paper_id", "")).strip() == paper_id:
            return payload
    return None


def _set_manual_bucket(payload: dict[str, object], target: str) -> None:
    if target == "rejected":
        payload["manual_bucket"] = "rejected"
        return
    payload["manual_bucket"] = target
    payload["paper_role"] = "inspiration" if target == "inspiration" else "domain_core"


def _parse_manual_json(raw: str) -> dict[str, object] | None:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return sanitize_manual_paper_payload(payload)


def _merge_unique(existing: list[str], incoming: list[str]) -> list[str]:
    return list(dict.fromkeys([*existing, *incoming]))


def _ensure_selected(existing: list[str], incoming: list[str]) -> list[str]:
    current = list(existing)
    for paper_id in incoming:
        if paper_id not in current:
            current.append(paper_id)
    return current


def _persist_checkpoint(*, path: Path, checkpoint: LiteratureCheckpoint | IdeaCheckpoint | ValidationCheckpoint) -> None:
    write_json(path, to_plain_dict(checkpoint))


def _prompt_manual_paper() -> dict[str, object] | None:
    title = input("Manual paper title (blank to cancel): ").strip()
    if not title:
        return None
    paper_id = input("Paper id (blank for auto): ").strip()
    url = input("URL: ").strip()
    year_raw = input("Year: ").strip()
    abstract = input("Abstract: ").strip()
    role = input("Role [domain_core/inspiration]: ").strip().lower() or "domain_core"
    year = int(year_raw) if year_raw.isdigit() else None
    return sanitize_manual_paper_payload({
        "title": title,
        "paper_id": paper_id,
        "url": url,
        "year": year,
        "abstract": abstract,
        "paper_role": "inspiration" if role == "inspiration" else "domain_core",
    })
