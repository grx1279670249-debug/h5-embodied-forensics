"""Joint public reports for a nine-point concrete surface and the visible bar contour."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from forensics.inference.h5_view_evidence import B_MASK, EXPOSED, LIP, MIMIC, STATES, Channel, Evidence


VERSION = "surface_visual.v2"
ALL_SURFACE = (1 << 9) - 1
ALL_CONTOUR = 7
UNASSESSED = "unassessed"


@dataclass(frozen=True)
class SurfaceReport:
    surface_mask: int
    exposure: str
    contour_mask: int = 0
    shape: str = UNASSESSED

    def __post_init__(self):
        if (type(self.surface_mask) is not int or type(self.contour_mask) is not int or
                not 0 <= self.surface_mask <= ALL_SURFACE or not 0 <= self.contour_mask <= ALL_CONTOUR):
            raise ValueError("surface or contour mask out of scope")
        if self.exposure not in {"unknown", "not_seen", "seen"} or self.shape not in {UNASSESSED, "cue", "suspected", "clear"}:
            raise ValueError("unrecognized surface report")
        if self.surface_mask == 0 and self.exposure != "unknown":
            raise ValueError("no visible surface for exposure assessment")
        if self.exposure != "seen" and self.contour_mask:
            raise ValueError("no reported bar to support a contour")
        if (self.shape != UNASSESSED) != (self.contour_mask == ALL_CONTOUR):
            raise ValueError("shape assessment requires the registered three-point contour")

    @property
    def extent(self):
        if self.surface_mask == ALL_SURFACE:
            return "full"
        return "partial" if self.surface_mask else "none"

    @property
    def local_negative(self):
        return self.surface_mask == ALL_SURFACE and self.exposure == "not_seen"

    def coarsen(self):
        if self.shape == UNASSESSED:
            return "v:0:unknown"
        return f"v:{self.contour_mask}:{self.shape}"

    def to_wire(self):
        return dict(schema=VERSION, surface_mask=self.surface_mask, surface_extent=self.extent,
                    exposure=self.exposure, contour_mask=self.contour_mask, shape=self.shape)

    @classmethod
    def from_wire(cls, payload):
        fields = {"schema", "surface_mask", "surface_extent", "exposure", "contour_mask", "shape"}
        if set(payload) != fields or payload["schema"] != VERSION:
            raise ValueError("unsupported visual report")
        report = cls(payload["surface_mask"], payload["exposure"], payload["contour_mask"], payload["shape"])
        if payload["surface_extent"] != report.extent:
            raise ValueError("coverage label and mask disagree")
        return report


@dataclass(frozen=True)
class SurfaceChannel(Channel):
    exposure_if_buckled: float
    exposure_if_not_buckled: float
    exposure_sensitivity: float
    exposure_specificity: float

    @classmethod
    def from_protocol(cls, config):
        fields = config["surface_observation"]
        if fields["schema"] != VERSION:
            raise ValueError("unsupported surface model")
        return cls(**vars(Channel.from_protocol(config)),
                   **{k:fields[k] for k in ("exposure_if_buckled", "exposure_if_not_buckled",
                                             "exposure_sensitivity", "exposure_specificity")})

    def exposure_probabilities(self):
        return np.where(B_MASK, self.exposure_if_buckled, self.exposure_if_not_buckled)

    @lru_cache(maxsize=1024)
    def law(self, recipe):
        if recipe[0] == "us":
            return super().law(recipe)
        if recipe[0] != VERSION:
            raise ValueError("v2 visual evidence requires a v2 recipe; replay legacy visual data with its v1 model")
        _, quality, bars, surfaces = recipe
        if (len(bars) != 3 or len(surfaces) != 3 or not 0 <= quality <= 1 or
                any(type(x) is not int or not 0 <= x <= ALL_CONTOUR for x in bars) or
                any(type(x) is not int or not 0 <= x <= ALL_SURFACE for x in surfaces)):
            raise ValueError("invalid surface recipe")
        rows = defaultdict(lambda: np.zeros(len(STATES)))
        for lip, (bar, surface) in enumerate(zip(bars, surfaces)):
            in_lip = (LIP == lip).astype(float)
            unread = SurfaceReport(surface, "unknown")
            if not surface:
                rows[unread] += in_lip
                continue
            rows[unread] += in_lip * self.visual_reject
            ready = in_lip * (1-self.visual_reject)
            visible_bar = EXPOSED.astype(bool) & bool(bar)
            detected = np.where(visible_bar, self.exposure_sensitivity, 1-self.exposure_specificity)
            rows[SurfaceReport(surface, "not_seen")] += ready*(1-detected)
            # A reported bar-like detail has the same optical mask whether genuine or misidentified.
            seen = ready*detected
            if bar != ALL_CONTOUR:
                rows[SurfaceReport(surface, "seen", bar)] += seen
                continue
            apparent = (B_MASK & visible_bar) | (MIMIC == 2)
            cue = np.where(apparent, self.visual_sensitivity*quality, self.visual_fp)
            for label, chance in (("cue",cue), ("suspected",(1-cue)*.1), ("clear",(1-cue)*.9)):
                rows[SurfaceReport(surface, "seen", bar, label)] += seen*chance
        # Exclude reports impossible in every latent state for this camera.
        labels = tuple(label for label, values in rows.items() if np.any(values))
        matrix = np.stack([rows[label] for label in labels])
        if np.min(matrix) < 0 or not np.allclose(matrix.sum(axis=0),1,rtol=0,atol=1e-12):
            raise ArithmeticError("joint surface likelihood does not close")
        matrix.setflags(write=False)
        return labels, matrix

    @lru_cache(maxsize=256)
    def coarsened_law(self, recipe):
        labels, matrix = self.law(recipe)
        reduced = tuple(dict.fromkeys(label.coarsen() for label in labels))
        grouped = np.stack([matrix[[i for i,label in enumerate(labels) if label.coarsen()==key]].sum(axis=0)
                            for key in reduced])
        grouped.setflags(write=False)
        return reduced, grouped


def with_exposure(cell, uniform, relation):
    """Draw only exposure, keeping B and all other episode-shared states fixed."""
    if not 0 <= uniform < 1 or len(relation) != 2 or any(not 0 <= v <= 1 for v in relation):
        raise ValueError("invalid exposure draw")
    b, _, lip, mimic, internal, contact = cell
    return (b, int(uniform < relation[0 if b else 1]), lip, mimic, internal, contact)


def sample_surface(cell, recipe, channel, draws):
    """Four named independent readout slots; one rejection draw for this capture and site."""
    _, quality, bars, surfaces = recipe
    b, exposed, lip, mimic, _, _ = cell
    reject, detect, cue_noise, weak = draws
    surface, bar = surfaces[lip], bars[lip]
    if not surface or reject < channel.visual_reject:
        return SurfaceReport(surface, "unknown")
    actual_contour = bar if exposed else 0
    chance_seen = channel.exposure_sensitivity if actual_contour else 1-channel.exposure_specificity
    if detect >= chance_seen:
        return SurfaceReport(surface, "not_seen")
    if bar != ALL_CONTOUR:
        return SurfaceReport(surface, "seen", bar)
    chance_cue = channel.visual_sensitivity*quality if (b and exposed) or mimic == 2 else channel.visual_fp
    label = "cue" if cue_noise < chance_cue else ("suspected" if weak < .1 else "clear")
    return SurfaceReport(surface, "seen", bar, label)


class SurfaceEvidence(Evidence):
    """Preserve original observations for other components and all historical v1 consumers."""
    def __init__(self, prior, config):
        super().__init__(prior, Channel.from_protocol(config))
        self.visual_channel = SurfaceChannel.from_protocol(config)
        self.components = frozenset(config["surface_observation"]["components"])
        self.masks_seen = defaultdict(int)
        self.full_views = set()
        self.exposure_seen = set()
        self.exposure_negative = set()
        self.partial_absence = set()

    def channel_for(self, pid):
        if pid.split(":",1)[0] in self.components:
            return self.visual_channel
        return super().channel_for(pid)

    def _record_reading(self, pid, root, recipe, reading):
        if not isinstance(reading, SurfaceReport):
            super()._record_reading(pid, root, recipe, reading)
            return
        self.masks_seen[pid] |= reading.surface_mask
        if reading.extent == "full":
            self.full_views.add(pid)
        if reading.exposure == "seen":
            self.exposure_seen.add(pid)
        elif reading.local_negative:
            self.exposure_negative.add(pid)
        elif reading.exposure == "not_seen":
            self.partial_absence.add(pid)
        if reading.shape == UNASSESSED:
            self.unknown.add(pid)
            return
        self.qualified.add(pid)
        if reading.shape == "cue":
            self.cues[pid] = self.cues.get(pid, 0) + 1
            self.direct_candidates.add(pid)
            self.direct_sources.setdefault(pid, []).append(root)
        elif reading.shape == "clear":
            self.clear.add(pid)

    def surface_summary(self):
        conflicts = self.exposure_seen & self.exposure_negative
        def scoped(items):
            return sorted(p for p in items if p.split(":",1)[0] in self.components)
        return dict(schema=VERSION, surface_union_masks=dict(self.masks_seen),
                    full_single_capture=sorted(self.full_views), exposure_seen=sorted(self.exposure_seen),
                    full_local_negative=sorted(self.exposure_negative), partial_not_seen=sorted(self.partial_absence),
                    exposure_conflicts=sorted(conflicts),
                    local_exposure_checked=sorted((self.exposure_seen | self.exposure_negative) - conflicts),
                    shape_assessed=scoped(self.qualified), shape_cues=scoped(self.cues), shape_no_cue=scoped(self.clear))
