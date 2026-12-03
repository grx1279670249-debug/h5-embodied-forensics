"""Two public interventions on the frozen adaptive visual/ultrasound rule.

A trace describes every registered review option in the current column,
including options that did not qualify for the action actually chosen.
"""
from collections import Counter
from enum import IntFlag
import hashlib
import math

from forensics.policies.h5_view_allocation import Allocation, as_recipe


class Exclusion(IntFlag):
    OUTSIDE_LIST = 1
    EXTRA_LIMIT = 2
    COLUMN_LIMIT = 4
    US_LIMIT = 8
    RESERVED_FOR_OTHER_PIERS = 16
    TARGET_REPEAT_LIMIT = 32
    POSE_LIMIT = 64
    NO_PUBLIC_PATH = 128
    ACTION_UNAFFORDABLE = 256
    NEXT_ACTION_UNAFFORDABLE = 512
    NONPOSITIVE_VALUE = 1024


TECHNICAL = int(Exclusion.TARGET_REPEAT_LIMIT | Exclusion.POSE_LIMIT |
                Exclusion.NO_PUBLIC_PATH | Exclusion.ACTION_UNAFFORDABLE |
                Exclusion.NEXT_ACTION_UNAFFORDABLE | Exclusion.NONPOSITIVE_VALUE)
ROW_FIELDS = ("exclusion_bits", "expected_gain", "score_per_added_second",
              "rank_among_selectable", "rank_within_modality_before_list_and_quota")
PRICE_FIELDS = ("outbound_and_service_s", "onward_to_next_with_service_s", "incremental_s")
PIERS = ("P1", "P2", "P3")


def pier_of(column):
    pier = column.split("_", 1)[0]
    if pier not in PIERS:
        raise ValueError("unregistered pier " + column)
    return pier


class QuoteBook:
    """Public, immutable costs shared by same-location decision windows."""
    def __init__(self, access):
        self.access = access
        self.options = {
            cid: sorted(aid for aid, op in access.options.items() if op["cid"] == cid)
            for cid in access.catalog["column_component_ids"]
        }
        self.tables = {}

    def quote(self, inspection, cid, next_id):
        node = inspection.node
        identity = hashlib.sha256(repr((cid, node, next_id)).encode()).hexdigest()
        if identity not in self.tables:
            direct = inspection.bound(next_id) if next_id is not None else 0.
            prices = []
            for aid in self.options[cid]:
                destination = self.access.options[aid]["node"]
                outbound = inspection.bound(aid)
                onward = inspection.bound(next_id, destination) if next_id is not None else 0.
                incremental = (max(inspection.fixed(aid), outbound + onward - direct)
                               if next_id is not None else outbound)
                prices.append([v if math.isfinite(v) else None for v in (outbound, onward, incremental)])
            self.tables[identity] = dict(column=cid, node=node, next_action=next_id,
                                         direct_s=direct if math.isfinite(direct) else None, prices=prices)
        return identity, self.tables[identity]


class CandidateQuotaAllocation(Allocation):
    """The candidate and pier-quota switches do not change the evidence score."""
    def __init__(self, access, prior, conf, *, expand, reserve):
        super().__init__("adaptive_both", access, prior, conf)
        self.expand = expand
        self.reserve = reserve
        self.by_pier = Counter()
        self.cell_gain_cache = {}

    def quota(self):
        used = [self.by_pier[p] for p in PIERS]
        if sum(used) != self.us:
            raise ValueError("assigned and paid ultrasound counts differ")
        if self.reserve:
            dedicated = [int(n == 0) for n in used]
            shared = self.conf["us_limit_per_bridge"] - len(PIERS) - sum(max(0, n - 1) for n in used)
        else:
            dedicated = [0] * len(PIERS)
            shared = self.conf["us_limit_per_bridge"] - self.us
        if shared < 0 or shared + sum(dedicated) + self.us != self.conf["us_limit_per_bridge"]:
            raise ValueError("ultrasound quota conservation violated")
        return dict(used_by_pier=used, dedicated_remaining=dedicated, shared_remaining=shared,
                    total_used=self.us, extra_used=self.extra)

    def token(self, cid):
        if self.us >= self.conf["us_limit_per_bridge"]:
            return None
        if self.reserve and self.by_pier[pier_of(cid)] == 0:
            return pier_of(cid)
        return "shared" if self.quota()["shared_remaining"] > 0 else None

    def accept(self, choice):
        op = self.access.options[choice["action"]]
        if op["mode"] == "us":
            if self.token(op["cid"]) is None:
                raise ValueError("target pier has no ultrasound token")
            self.by_pier[pier_of(op["cid"])] += 1
        super().accept(choice)
        self.quota()

    def _legacy_groups(self, cid, state):
        points = [p for p in self.access.ids if self.access.patches[p]["component_id"] == cid]
        def high(p):
            return -self.prior[p], p
        untouched = [p for p in points if p not in state.qualified]
        return {
            "cue": sorted((p for p in points if p in state.cues),
                          key=lambda p: (-state.probability(p), p))[:4],
            "unreadable": sorted((p for p in untouched if p in state.unknown), key=high)[:3],
            "high_unqualified": sorted(untouched, key=high)[:3],
            "low_unqualified": sorted(untouched, key=lambda p: (self.prior[p], p))[:2],
            "fixed_priority_contact": self.nominal_us[cid][:2],
        }

    def _gain(self, state, pid, recipe):
        weights = state.weights(pid)
        cached = self.cell_gain_cache.get(pid)
        if cached is None or cached[0] is not weights:
            cached = (weights, {})
            self.cell_gain_cache[pid] = cached
        values = cached[1]
        if recipe not in values:
            values[recipe] = state.gain(pid, recipe, self.conf["miss_to_false_referral_loss"],
                                        self.conf["loss_tie_weight"])
        return values[recipe]

    def select(self, cid, state, public_context, book, price_table):
        groups = self._legacy_groups(cid, state)
        pool = set().union(*(set(xs) for xs in groups.values()))
        quota = self.quota()
        token = self.token(cid)
        extra_cap = self.extra >= self.conf["extra_limit_per_bridge"]
        column_cap = self.by_column[cid] >= self.conf["extra_limit_per_column"]
        option_ids = book.options[cid]
        now = public_context["clock"]
        budget = public_context["budget"]
        poses = public_context["pose_counts"]
        rows = []
        eligible = []
        shadow = {"visual": [], "us": []}
        for idx, (aid, price) in enumerate(zip(option_ids, price_table["prices"])):
            op = self.access.options[aid]
            pid, mode = op["pid"], op["mode"]
            bits = 0
            if pid not in pool and not (self.expand and mode == "us"):
                bits |= Exclusion.OUTSIDE_LIST
            if extra_cap:
                bits |= Exclusion.EXTRA_LIMIT
            if column_cap:
                bits |= Exclusion.COLUMN_LIMIT
            if mode == "us" and token is None:
                bits |= (Exclusion.US_LIMIT if self.us == self.conf["us_limit_per_bridge"]
                         else Exclusion.RESERVED_FOR_OTHER_PIERS)
            if self.by_target[pid, mode] >= 2:
                bits |= Exclusion.TARGET_REPEAT_LIMIT
            if poses.get(("severe:" + cid, op["pose"]), 0) >= self.conf["coverage_camera_poses_limit"]:
                bits |= Exclusion.POSE_LIMIT
            outbound, onward, incremental = price
            if outbound is None or onward is None or incremental is None:
                bits |= Exclusion.NO_PUBLIC_PATH
            else:
                if now + outbound > budget + 1e-8:
                    bits |= Exclusion.ACTION_UNAFFORDABLE
                if price_table["next_action"] is not None and now + outbound + onward > budget + 1e-8:
                    bits |= Exclusion.NEXT_ACTION_UNAFFORDABLE
            gain = self._gain(state, pid, as_recipe(op["recipe"]))
            rate = ((1 - self.conf["failure"]) * gain / incremental
                    if incremental is not None and incremental > 0 else None)
            if rate is None or rate <= 1e-12:
                bits |= Exclusion.NONPOSITIVE_VALUE
            flags = int(bits)
            rows.append([flags, gain, rate, 0, 0])
            if not flags:
                eligible.append((-rate, aid, idx))
            if not flags & TECHNICAL:
                shadow[mode].append((-rate, aid, idx))
        eligible.sort()
        for rank, (_, _, idx) in enumerate(eligible, 1):
            rows[idx][3] = rank
        for items in shadow.values():
            for rank, (_, _, idx) in enumerate(sorted(items), 1):
                rows[idx][4] = rank
        choice = None
        if eligible:
            _, aid, idx = eligible[0]
            op = self.access.options[aid]
            pid = op["pid"]
            choice = dict(action=aid, reason="expected_referral_loss_per_incremental_second",
                          target=pid, prior=self.prior[pid], had_cue=pid in state.cues,
                          expected_gain=rows[idx][1], incremental_cost_s=price_table["prices"][idx][2],
                          score=rows[idx][2])
        trace = dict(legacy_groups=groups, quota_before=quota, extra_on_column=self.by_column[cid],
                     offered_token=token, rows=rows, selected=None if choice is None else choice["action"])
        return choice, trace
