#!/usr/bin/env python3
"""Private, descriptive analysis of already archived candidate-review episodes.

Standard library only. No project imports, geometry/world construction, random
sampling, policy inference, replay, SSH, or mutation of source artifacts. Reads
result/private/review_audit and only selected fields from typed_audit. Large
accepted-observation arrays and public.json.gz are never materialized.

This is an analysis, not an independent acceptance audit. Terminal matching is
quoted from result.json; no new truth-to-track matching is performed. Private
truth annotations in the output must not become policy inputs. Output files
are created exclusively: existing reports cannot be silently overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re


SCHEMA = "p2.private_candidate_review_summary.v1"
KINDS = ("real_correct_category", "real_wrong_category",
         "transient_false_instance", "mixed")
KIND_ZH = {"real_correct_category": "真例且类别正确",
           "real_wrong_category": "真例错类",
           "transient_false_instance": "瞬时假例",
           "mixed": "混合来源"}


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SelectiveJSON:
    """Bounded-buffer JSON subtree scanner; retained values use json.loads.

    Discarded subtrees are structurally scanned, not semantically revalidated.
    Reading to EOF checks gzip completion/CRC. Acceptance validation is separate.
    """

    tokens = re.compile(r'[\[\]{}"\\]')
    scalar_end = re.compile(r'[,\]}\s]')

    def __init__(self, handle):
        self.handle = handle
        self.buffer = ""
        self.offset = 0
        self.eof = False

    def fill(self):
        if self.offset == len(self.buffer):
            self.buffer = self.handle.read(65536)
            self.offset = 0
            self.eof = not self.buffer
        return not self.eof

    def peek(self):
        return self.buffer[self.offset] if self.fill() else ""

    def take(self):
        char = self.peek()
        if not char:
            raise ValueError("Unexpected JSON EOF")
        self.offset += 1
        return char

    def whitespace(self):
        while self.peek() and self.peek().isspace():
            self.offset += 1

    def expect(self, char):
        self.whitespace()
        if self.take() != char:
            raise ValueError("Expected JSON delimiter " + char)

    def value(self, retain=False):
        self.whitespace()
        first = self.take()
        pieces = [first] if retain else None
        if first not in '[{"':
            while self.fill():
                match = self.scalar_end.search(self.buffer, self.offset)
                end = len(self.buffer) if match is None else match.start()
                if retain:
                    pieces.append(self.buffer[self.offset:end])
                self.offset = end
                if match is not None:
                    break
            return json.loads("".join(pieces)) if retain else None
        depth = 0 if first == '"' else 1
        in_string = first == '"'
        escaped = False
        while self.fill():
            start = self.offset
            if escaped:
                self.offset += 1
                escaped = False
                if retain:
                    pieces.append(self.buffer[start:self.offset])
                continue
            match = self.tokens.search(self.buffer, self.offset)
            if match is None:
                if retain:
                    pieces.append(self.buffer[self.offset:])
                self.offset = len(self.buffer)
                continue
            char = match.group()
            self.offset = match.end()
            if retain:
                pieces.append(self.buffer[start:self.offset])
            if in_string:
                if char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                    if depth == 0:
                        return json.loads("".join(pieces)) if retain else None
            elif char == '"':
                in_string = True
            elif char in "[{":
                depth += 1
            elif char in "]}":
                depth -= 1
                if depth == 0:
                    return json.loads("".join(pieces)) if retain else None
        raise ValueError("Incomplete JSON subtree")

    def object(self, select):
        """select(key, reader) consumes that key's value and returns its result."""
        self.expect("{")
        result = {}
        self.whitespace()
        if self.peek() == "}":
            self.take()
            return result
        while True:
            key = self.value(True)
            if not isinstance(key, str):
                raise ValueError("Nonstring JSON object key")
            self.expect(":")
            keep, value = select(key, self)
            if keep:
                result[key] = value
            self.whitespace()
            delimiter = self.take()
            if delimiter == "}":
                return result
            if delimiter != ",":
                raise ValueError("Invalid JSON object delimiter")


def read_typed_tracks(path):
    fields = {"task_kind", "tracks", "current", "status", "component_id"}

    def task_field(key, reader):
        keep = key in fields
        return keep, reader.value(keep)

    def task(key, reader):
        return True, reader.object(task_field)

    def root(key, reader):
        if key == "tasks":
            return True, reader.object(task)
        return False, reader.value(False)

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        reader = SelectiveJSON(handle)
        result = reader.object(root)
        reader.whitespace()
        if reader.peek():
            raise ValueError("Trailing data in typed archive")
    return result["tasks"]


def source_rows(refs, binding_index, truths):
    rows = []
    for ref in refs:
        key = (ref["capture_root"], ref["detection_id"])
        if key not in binding_index:
            raise ValueError("Missing private detection binding: " + repr(key))
        binding = binding_index[key]
        truth_id = binding["truth_id"]
        if binding["is_false_positive"]:
            if truth_id is not None:
                raise ValueError("False binding has a truth identity")
            kind = "transient_false_instance"
        else:
            truth = truths[truth_id]
            kind = ("real_correct_category" if binding["reported_category"] ==
                    truth["category"] else "real_wrong_category")
        rows.append(dict(ref, source_kind=kind, truth_id=truth_id,
                         reported_category=binding["reported_category"],
                         true_category=None if truth_id is None else truths[truth_id]["category"],
                         attribute_truth_applies=binding.get("attribute_truth_applies")))
    return rows


def source_kind(rows):
    if not rows:
        raise ValueError("Candidate lacks origin references")
    kinds = {row["source_kind"] for row in rows}
    identities = {row["truth_id"] for row in rows if row["truth_id"] is not None}
    return next(iter(kinds)) if len(kinds) == 1 and len(identities) <= 1 else "mixed"


def analyze_episode(directory):
    paths = {name: directory / filename for name, filename in (
        ("result", "result.json"), ("private", "private.json.gz"),
        ("review", "review_audit.json.gz"), ("typed", "typed_audit.json.gz"))}
    inputs = {name: {"path": str(path), "bytes": path.stat().st_size,
                     "sha256": sha256(path)} for name, path in paths.items()}
    result = read_json(paths["result"])
    private = read_json(paths["private"])
    review = read_json(paths["review"])
    typed = read_typed_tracks(paths["typed"])
    truths = {row["truth_id"]: row for component in private["inventory"].values()
              for row in component["instances"]}
    observations = {row["capture_root"]: row for row in private["observation_audits"]}
    if len(observations) != len(private["observation_audits"]):
        raise ValueError("Duplicate private observation capture roots")
    bindings = {}
    for observation in observations.values():
        for binding in observation.get("detection_bindings", []):
            key = (observation["capture_root"], binding["detection_id"])
            if key in bindings:
                raise ValueError("Duplicate private detection source")
            bindings[key] = binding
    acquisition = {row["capture_root"]: row for row in private["execution_random_audits"]}
    events_by_track = defaultdict(list)
    for event in review["events"]:
        events_by_track[(event["task_id"], event["target_track_id"])].append(event)
    matches = {row["track_id"]: row["truth_id"]
               for task in result["terminal"]["inventory"]["tasks"].values()
               for row in task["instance_metrics"]["matches"]}
    candidates = []
    events = []
    for task_id, task in typed.items():
        if task["task_kind"] != "inventory":
            continue
        sidecar = review["snapshot"]["tasks"].get(task_id, {}).get("candidates", {})
        for track in task["tracks"]:
            track_id = track["track_id"]
            state = sidecar.get(track_id, {})
            track_events = events_by_track.get((task_id, track_id), [])
            # original_clue_refs is frozen at the first review registration;
            # it can contain multiple pre-review captures, not only birth.
            refs = state.get("original_clue_refs") or track["observation_refs"]
            original = source_rows(refs, bindings, truths)
            all_sources = source_rows(track["observation_refs"], bindings, truths)
            kind = source_kind(original)
            actual = [e for e in track_events if e["actual_attempt_added"]]
            counts = Counter(e["outcome"] for e in actual)
            if state and dict(counts) != state["outcome_counts"]:
                raise ValueError("Recorded candidate outcomes disagree with event counts")
            if state and len(actual) != state["actual_review_attempts"]:
                raise ValueError("Recorded candidate attempt count disagrees with events")
            row = dict(episode=directory.name, task_id=task_id, track_id=track_id,
                       category=track["category"], initial_source_kind=kind,
                       original_clue_source_rows=original,
                       original_clue_capture_count=len({r["capture_root"] for r in original}),
                       original_clue_is_first_review_prefix=bool(state),
                       terminal_source_kind=source_kind(all_sources),
                       terminal_observation_source_rows=all_sources,
                       terminal_match_truth_id=matches.get(track_id),
                       actual_review_attempts=len(actual), outcome_counts=dict(counts),
                       review_evidence_status=state.get("review_evidence_status", "unreviewed"),
                       current=track.get("current"), base_track_retained=True,
                       review_limit_reached_unresolved=state.get("review_limit_reached_unresolved"),
                       identity_conflicts=state.get("identity_conflicts", []))
            candidates.append(row)
            for event in track_events:
                intent = review["intents"][event["intent_id"]]["intent"]
                target = intent["target_snapshot"]
                prefix_sources = source_rows(target["base_observation_refs"], bindings, truths)
                relevant_truths = {r["truth_id"] for r in prefix_sources if r["truth_id"]}
                cap = event.get("capture_root")
                nearby_refs = [dict(capture_root=cap, detection_id=did)
                               for did in event["nearby_detection_ids"]]
                observed = observations.get(cap, {})
                events.append(dict(episode=directory.name, task_id=task_id, track_id=track_id,
                    initial_source_kind=kind, step_index=event["step_index"],
                    outcome=event["outcome"], reason=event["reason"],
                    actual_attempt_added=event["actual_attempt_added"], capture_root=cap,
                    actual_observation_admitted=event["actual_observation_admitted"],
                    execution_id=event["execution_id"], intent_id=event["intent_id"],
                    pre_review_source_rows=prefix_sources,
                    nearby_private_sources=source_rows(nearby_refs, bindings, truths),
                    post_track_linked_detection_ids=event["post_track_linked_detection_ids"],
                    actual_observability=event["actual_observability"],
                    acquisition_random_audit=acquisition.get(cap),
                    relevant_truth_draws=[d for d in observed.get("instance_draws", [])
                                          if d["truth_id"] in relevant_truths]))
    truth_rows = []
    for truth_id, truth in truths.items():
        draws = [(obs, draw) for obs in observations.values()
                 for draw in obs.get("instance_draws", []) if draw["truth_id"] == truth_id]
        matched = [track for track, identity in matches.items() if identity == truth_id]
        qualified = [(obs, draw) for obs, draw in draws if draw["qualified"]]
        detected = [(obs, draw) for obs, draw in draws if draw["detected"]]
        truth_rows.append(dict(truth, episode=directory.name,
            recorded_inventory_capture_count=len(draws),
            geometric_status_counts=dict(Counter(draw["geometric_status"] for _, draw in draws)),
            eligible_capture_count=len(qualified), detected_capture_count=len(detected),
            detected_correct_category_count=sum(draw.get("classification_correct") is True
                                               for _, draw in detected),
            eligible_capture_roots=[obs["capture_root"] for obs, _ in qualified],
            terminal_matched_track_ids=matched,
            observed_omission_stage=(None if matched else
                "no_qualified_executed_capture" if not qualified else
                "qualified_but_never_detected" if not detected else
                "detected_but_terminal_unmatched_requires_category_association_diagnosis"),
            nominal_full_catalog_opportunities="not_computed_requires_separate_geometry_analysis"))
    unavailable_properties = []
    for task_id, metric in result["terminal"]["inventory"]["tasks"].items():
        tracks = {track["track_id"]: track for track in typed[task_id]["tracks"]}
        for prop in metric["attribute_metrics"]["per_property"]:
            if prop["compared"]:
                continue
            track = tracks.get(prop["track_id"])
            state = None if track is None else track["attributes"][prop["property_id"]]
            unavailable_properties.append(dict(prop, episode=directory.name, task_id=task_id,
                current_property_state=state))
    actual = [event for event in events if event["actual_attempt_added"]]
    if len(actual) != result["actual_review_attempts"]:
        raise ValueError("Actual review count disagrees with result.json")
    if Counter(event["outcome"] for event in actual) != Counter(result["review_outcomes"]):
        raise ValueError("Review outcome counts disagree with result.json")
    # Check source artifacts were not changed during this read.
    for name, path in paths.items():
        if path.stat().st_size != inputs[name]["bytes"] or sha256(path) != inputs[name]["sha256"]:
            raise ValueError("Input changed during analysis: " + str(path))
    return dict(episode=directory.name, inputs=inputs, candidates=candidates,
                review_events=events, truths=truth_rows,
                unavailable_truth_properties=unavailable_properties,
                terminal_inventory_overall=result["terminal"]["inventory"]["overall"],
                terminal_inventory_tasks=result["terminal"]["inventory"]["tasks"],
                private_detection_count=len(bindings),
                private_false_detection_count=sum(row["is_false_positive"] for row in bindings.values()),
                terminal_matching_recomputed=False)


def aggregate(episodes):
    candidates = [row for episode in episodes for row in episode["candidates"]]
    events = [row for episode in episodes for row in episode["review_events"] if row["actual_attempt_added"]]
    captures = [row["capture_root"] for row in events if row["capture_root"] is not None]
    totals = Counter()
    for episode in episodes:
        for key in ("true_instance_count", "reported_instance_count", "matched_instances",
                    "omissions", "false_positive_predictions", "required_truth_properties",
                    "compared_truth_properties"):
            totals[key] += episode["terminal_inventory_overall"][key]
    groups = {}
    for kind in KINDS:
        subset = [row for row in candidates if row["initial_source_kind"] == kind]
        group_events = [row for row in events if row["initial_source_kind"] == kind]
        groups[kind] = dict(candidate_count=len(subset),
            final_status_counts=dict(Counter(row["review_evidence_status"] for row in subset)),
            review_outcome_counts=dict(Counter(row["outcome"] for row in group_events)),
            candidates_with_each_outcome={outcome: sum(row["outcome_counts"].get(outcome, 0) > 0
                                                       for row in subset)
                                          for outcome in ("support", "refutation", "unknown")})
    return dict(episode_count=len(episodes), terminal_inventory_totals=dict(totals),
        candidate_count=len(candidates), actual_review_attempts=len(events),
        unique_review_capture_roots=len(set(captures)),
        repeated_review_capture_roots=len(captures)-len(set(captures)),
        failed_review_acquisition_count=sum(bool((row["acquisition_random_audit"] or {}).get("failed"))
                                            for row in events),
        admitted_review_observation_count=sum(row["actual_observation_admitted"] for row in events),
        review_outcome_counts=dict(Counter(row["outcome"] for row in events)),
        unknown_reason_counts=dict(Counter(row["reason"] for row in events if row["outcome"] == "unknown")),
        candidate_attempt_count_distribution=dict(Counter(str(row["actual_review_attempts"]) for row in candidates)),
        unreviewed_candidates=[{"episode": row["episode"], "track_id": row["track_id"]}
                               for row in candidates if not row["actual_review_attempts"]],
        origin_groups=groups,
        private_false_detection_count=sum(ep["private_false_detection_count"] for ep in episodes),
        terminal_unmatched_truths=[{"episode": row["episode"], "truth_id": row["truth_id"]}
            for ep in episodes for row in ep["truths"] if not row["terminal_matched_track_ids"]])


def chinese_notes(report):
    total = report["aggregate"]
    inventory = total["terminal_inventory_totals"]
    lines = ["本报告仅解析已归档数据并做算术汇总，属于私有描述性分析，不是独立验收。",
             "真值来源标签不得传入策略；复核旁账不删除原候选，不计算校准存在概率，也不代表工程完成。",
             "候选分母与实际复核次数、capture 分母分别统计；不同回合相同 track_id/truth_id 不合并。",
             f"{total['episode_count']} 回合、{total['candidate_count']} 条候选、"
             f"{total['actual_review_attempts']} 次实际复核；结果 {total['review_outcome_counts']}；"
             f"不同复核 capture 引用 {total['unique_review_capture_roots']}（含失败采集），"
             f"重复引用 {total['repeated_review_capture_roots']}；"
             f"采集失败 {total['failed_review_acquisition_count']}，"
             f"实际观测被接纳 {total['admitted_review_observation_count']}。"]
    for kind, group in total["origin_groups"].items():
        lines.append(f"{KIND_ZH[kind]}：{group['candidate_count']} 条；"
                     f"复核次数 {group['review_outcome_counts']}；"
                     f"至少出现各结果的候选数 {group['candidates_with_each_outcome']}；"
                     f"终态 {group['final_status_counts']}。")
    lines.extend([f"未复核候选：{len(total['unreviewed_candidates'])} 条。",
                  f"unknown 原因：{total['unknown_reason_counts']}。",
                  f"终态匹配沿用 result.json：真实实例 {inventory['true_instance_count']}，"
                  f"命中 {inventory['matched_instances']}，遗漏 {inventory['omissions']}，"
                  f"未匹配候选 {inventory['false_positive_predictions']}；"
                  "未匹配候选包含错类真例，不能全部解释为瞬时假例。",
                  f"真例属性可比较 {inventory['compared_truth_properties']}/"
                  f"{inventory['required_truth_properties']}。"])
    for episode in report["episodes"]:
        for truth in episode["truths"]:
            if not truth["terminal_matched_track_ids"]:
                lines.append(f"漏例 {episode['episode']} / {truth['truth_id']}："
                    f"实际记录采集 {truth['recorded_inventory_capture_count']}，"
                    f"几何状态 {truth['geometric_status_counts']}，"
                    f"合格 {truth['eligible_capture_count']}、检出 {truth['detected_capture_count']}；"
                    f"观察链阶段 {truth['observed_omission_stage']}。")
        for prop in episode["unavailable_truth_properties"]:
            state = prop["current_property_state"]
            extra = "" if state is None else (
                f"，属性状态 {state['status']}，历史报告值 "
                f"{[value['value'] for value in state['estimates']]}")
            lines.append(f"不可比较属性 {episode['episode']} / {prop['truth_id']} / "
                         f"{prop['property_id']}：{prop['unavailable_reason']}{extra}。")
    lines.append("全目录名义可见/合格机会未计算。若需判断漏例属于目录几何盲区还是路线未到，"
                 "需另行只读纯几何扫描：使用冻结 prepared_design_v1 的全部488个inventory姿态/柱、"
                 "相同表面与固定遮挡、q>=0.75，对漏例连续中心统计名义可见/合格姿态；"
                 "另以实际采集列表核对访问。不要以旧q>=0.8结果代替，不构造/抽样新世界。")
    lines.append("四个新世界、阈值、目录与预算均不同于旧包；本报告不作旧新因果优劣比较。")
    return "\n\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parents[1] / "main_v1")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New analysis-only directory; existing output files are refused")
    args = parser.parse_args()
    directories = sorted(path for path in args.run_dir.glob("episode_*") if path.is_dir())
    if not directories:
        raise SystemExit("No archived episode directories found")
    episodes = [analyze_episode(path) for path in directories]
    report = dict(schema_version=SCHEMA, role="private_evaluation_only",
        analysis_script_sha256=sha256(Path(__file__)),
        independent_acceptance_audit=False, new_sampling=False, policy_inference=False,
        geometry_recomputed=False, terminal_matching_recomputed=False,
        old_new_causal_comparison=False, engineering_completion_assessed=False,
        method="Archived JSON/gzip parsing, source joins, counts; no producer imports or replay",
        aggregate=aggregate(episodes), episodes=episodes)
    notes = chinese_notes(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in (("candidate_review_private.json", json.dumps(report, ensure_ascii=False,
                               indent=2, allow_nan=False) + "\n"),
                              ("candidate_review_notes_zh.txt", notes)):
        with (args.output_dir / filename).open("x", encoding="utf-8") as handle:
            handle.write(content)
    print(notes)


if __name__ == "__main__":
    main()
