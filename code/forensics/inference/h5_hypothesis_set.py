"""A shared engineering-hypothesis posterior for one P2 column or its whole pier."""
from copy import deepcopy
from functools import lru_cache
import json
import math

import numpy as np

from forensics.inference.h5_prior_trust import SiteFactors, gamma_rule
from forensics.inference.h5_progression_physics import (
    DIRECTIONS, NodeTable, build_node_table, load_config, p2_geometry,
)
from forensics.inference.h5_progression_prior import (
    FAR_FIELDS, ProgressionPriorTrust, _demand_summary, _near_masses, far_likelihood, rank_patches,
)
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.h5_wp1b_survey import load_sensor_config


BEARING_FIELDS = {"schema", "capture_id", "column_id", "quality", "report"}
IMAGE_FIELDS = FAR_FIELDS | {"image_id", "pose"}


@lru_cache(maxsize=18)
def _table(geometry, cfg_json):
    return build_node_table(geometry, json.loads(cfg_json))


class Hypotheses(tuple):
    """Immutable table selection with a reusable, per-selection quadrature layout."""
    def __new__(cls, items):
        obj = super().__new__(cls, items)
        obj.grid = None
        return obj


def make_hypotheses(geometry, base_cfg=None, friction_prior=(.5, .5), mode="set"):
    geometry = tuple(sorted(geometry, key=lambda row: row.patch_id))
    cfg = deepcopy(load_config("agent") if base_cfg is None else base_cfg)
    if cfg.get("role") != "agent":
        raise ValueError("an agent configuration is required")
    if len(friction_prior) != 2 or min(friction_prior) < 0 or not math.isclose(sum(friction_prior), 1.):
        raise ValueError("two normalized friction probabilities required")
    cfg.update(bearing_mu_d=.20, junction_hazard_share=0., bearing_evidence=True)
    sensor = load_sensor_config("agent")
    for field in ("bearing_detection", "bearing_false_alarm"):
        cfg.setdefault(field, sensor[field])
    h00 = _table(geometry, json.dumps(cfg, sort_keys=True))
    if mode == "single":
        return Hypotheses([("h00", h00, 1.)])
    if mode == "conservative":
        c = dict(cfg, mu_z=h00.mu_z, bearing_mu_d=.25, junction_hazard_share=.05)
        return Hypotheses([("R2", _table(geometry, json.dumps(c, sort_keys=True)), 1.)])
    if mode != "set":
        raise ValueError("unsupported hypothesis set")
    items = []
    for j, share in enumerate((0., .20)):
        for k, friction in enumerate((.20, .25)):
            c = dict(cfg, mu_z=h00.mu_z, bearing_mu_d=friction, junction_hazard_share=share)
            t = h00 if j == 0 and k == 0 else _table(geometry, json.dumps(c, sort_keys=True))
            items.append((f"h{j}{k}", t, (.2 if j else .8)*friction_prior[k]))
    return Hypotheses(items)


def slip_nodes(table):
    """Clipping is a property of the raw latent demand, before the longitudinal min()."""
    cap = table.params["theta_cap"]
    if cap is None:
        return np.zeros_like(table.z, dtype=bool)
    threshold = math.log(cap / table.params["theta_bb"]["L"]) - table.params["log_offset"]["L"]
    return (table.direction[:, None] != "T") & (table.z >= threshold)


def bearing_likelihood(quality, report, detection=.8, false_alarm=.05):
    if (isinstance(quality, (bool,np.bool_)) or not isinstance(quality,(float,int,np.number))
            or not math.isfinite(quality) or not 0 <= quality <= 1):
        raise ValueError("bearing quality must be in [0,1]")
    if report not in ("seen","not_seen","unknown"):
        raise ValueError("invalid bearing report")
    if quality < .3 or report == "unknown":
        return None
    rates = np.array([false_alarm, .5 + (detection-.5)*min(1., (quality-.3)/.3)])
    return rates if report == "seen" else 1.-rates


class _Grid:
    """Constant state masses for the concatenated structural and Gamma quadratures."""
    def __init__(self, items):
        self.names = tuple(name for name,_,_ in items) + ("F",)
        self.within_structure = np.array([w for _,_,w in items],float)
        if (len(self.names) != len(set(self.names)) or min(self.within_structure) < 0
                or not np.isclose(sum(self.within_structure), 1., atol=1e-12,rtol=0)):
            raise ValueError("distinct hypotheses with normalized nonnegative weights required")
        self.tables = tuple(t for _,t,_ in items)
        first = self.tables[0]
        self.ids = first.patch_ids
        self.positions = {p:i for i,p in enumerate(self.ids)}
        self.column_ids = first.column_ids
        self.patch_column = first.patch_column
        self.columns = [np.flatnonzero(first.patch_column==j) for j in range(len(first.column_ids))]
        self.exposure = self._exposure(first.cfg)
        self.bearing = (first.cfg.get("bearing_detection", .8), first.cfg.get("bearing_false_alarm", .05))
        shares = [first.areas[idx]/math.fsum(first.areas[idx]) for idx in self.columns]
        self.fallback_spall_only = np.zeros(len(self.columns))
        self.fallback_slip = np.zeros(len(self.columns))
        b, s0, logw, slip = [], [], [], []
        for _,table,weight in items:
            if (table.patch_ids != first.patch_ids or table.column_ids != first.column_ids
                    or table.geometry != first.geometry or table.cfg["role"] != "agent"
                    or not np.array_equal(self.exposure,self._exposure(table.cfg))
                    or self.bearing != (table.cfg.get("bearing_detection", .8),table.cfg.get("bearing_false_alarm", .05))):
                raise ValueError("incompatible geometry, exposure or sensor across hypotheses")
            b.append(table.p_B)
            s0.append(table.p_Sprime)
            logw.append(table.log_weights)
            flags = slip_nodes(table)
            slip.append(flags)
            node_weights = np.exp(table.log_weights)
            self.fallback_slip += weight*(node_weights @ flags)
            for j,(idx, fraction) in enumerate(zip(self.columns,shares)):
                self.fallback_spall_only[j] += weight*(node_weights @ (table.p_Sprime[:,idx] @ fraction))
        # Gamma intensities are independent between columns even though the hypothesis is shared.
        intensity, lg = gamma_rule(1.,1.,first.cfg.get("gamma_order",32))
        cart = np.indices((len(lg),)*len(self.columns)).reshape(len(self.columns),-1).T
        fb = np.empty((len(cart),len(self.ids)))
        fs = np.empty_like(fb)
        for j,(idx,fraction) in enumerate(zip(self.columns,shares)):
            fb[:,idx] = -np.expm1(-intensity[cart[:,j],None]*fraction)
            fs[:,idx] = self.fallback_spall_only[j]
        b.append(fb)
        s0.append(fs)
        logw.append(lg[cart].sum(axis=1))
        slip.append(np.broadcast_to(self.fallback_slip,(len(fb),len(self.columns))))
        self.starts = np.r_[0, np.cumsum([len(w) for w in logw])[:-1]]
        self.node_group = np.repeat(np.arange(len(logw)),[len(w) for w in logw])
        self.logw = np.concatenate(logw)
        self.slip = np.concatenate(slip).T.copy()
        self.b = np.concatenate(b).T.copy()
        s_prime = np.concatenate(s0).T
        self.sp_only = (1.-self.b)*s_prime
        self.intact = (1.-self.b)*(1.-s_prime)
        self.s = self.b + self.sp_only

    @staticmethod
    def _exposure(cfg):
        if cfg["exposure_coupling"]=="A":
            return np.full(3,cfg["stage_a_exposure"],float)
        if cfg["exposure_coupling"]=="B":
            return np.array([cfg["exposure_probabilities"][k] for k in ("intact","spall_only","buckled")])
        raise ValueError("invalid exposure stage")


def _selection(items, geometry):
    if isinstance(items,Hypotheses):
        return items
    if geometry is None and any(not isinstance(t,NodeTable) for _,t,_ in items):
        geometry = p2_geometry()
    geometry = tuple(sorted(geometry or (),key=lambda z:z.patch_id))
    return Hypotheses([(name, t if isinstance(t,NodeTable) else _table(geometry,json.dumps(t,sort_keys=True)), w)
                       for name,t,w in items])


class HypothesisSetBelief:
    """Update one node-evidence vector per capture and only the affected site's conditional states."""
    def __init__(self, hypotheses, fallback_weight, channel=None, *, mode="adaptive",geometry=None):
        if not 0 <= fallback_weight < 1 or mode not in ("adaptive","fixed") or not hypotheses:
            raise ValueError("a structural hypothesis and valid mode/weight are required")
        self.hypotheses = _selection(hypotheses,geometry)
        if self.hypotheses.grid is None:
            self.hypotheses.grid = _Grid(self.hypotheses)
        g = self.grid = self.hypotheses.grid
        self.ids, self.positions = g.ids, g.positions
        self.priors = np.r_[(1.-fallback_weight)*g.within_structure, fallback_weight]
        self.mode, self.channel = mode, channel
        self.post_b = g.b.copy()
        self.post_s = g.s.copy()
        self.exposed_if_b = np.full(len(self.ids),g.exposure[2])
        self.far = {}
        self.legacy_far = {}
        self.sites = {}
        self.bearing_factors = {}
        self.captures = {}
        self.images = {}
        self.image_rows = {}
        self.assessed = set()
        self._log = g.logw.copy()
        self._excluded = np.zeros(len(self._log),dtype=np.int32)
        self._site_logs = {}
        self._weights = None
        self._compatibility = len(g.tables)==1 and fallback_weight==.5
        self._compat = (ProgressionPriorTrust(g.tables[0],self.channel,initial_trust=.5)
                        if self._compatibility else None)
        self._compat_snapshot = None

    def _bind(self, capture, signature):
        if not isinstance(capture,str) or not capture:
            raise ValueError("nonempty physical capture ID required")
        if capture not in self.captures:
            return True
        if signature != self.captures[capture]:
            raise ValueError("capture identity conflict")
        return False

    def _update_node_factor(self, tag, likelihood):
        if np.any(likelihood < 0) or not np.all(np.isfinite(likelihood)):
            raise ValueError("invalid node likelihood")
        positive = likelihood > 0
        values = np.zeros_like(likelihood)
        np.log(likelihood,out=values,where=positive)
        old = self._site_logs.get(tag)
        if old is not None:
            self._log -= old[0]
            self._excluded -= old[1]
        self._log += values
        self._excluded += ~positive
        self._site_logs[tag] = (values,~positive)
        self._weights = None

    def _refresh_site(self,i):
        law = np.ones(3)
        e_b = self.grid.exposure[2]
        if i in self.sites:
            masses = _near_masses(self.sites[i],self.channel,self.grid.exposure)
            law = masses.sum(axis=1)
            e_b = masses[2,1]/law[2] if law[2] else 0.
        if i in self.far:
            far = self.far[i]
            # Discard a node-independent constant, common across all hypotheses.
            a,b = np.exp(far-far.max())
            law *= (a,b,b)
        g = self.grid
        b = g.b[i]*law[2]
        s = b+g.sp_only[i]*law[1]
        norm = s+g.intact[i]*law[0]
        self._update_node_factor(("site",i),norm)
        self.post_b[i] = np.divide(b,norm,out=np.zeros_like(b),where=norm>0)
        self.post_s[i] = np.divide(s,norm,out=np.zeros_like(s),where=norm>0)
        self.exposed_if_b[i] = e_b

    def apply(self,capture,patch,recipe,reading):
        i = self.positions[patch]
        recipe = as_recipe(recipe)
        if isinstance(reading,dict):
            reading = SurfaceReport.from_wire(reading)
        sig = ("near",patch,recipe,reading)
        if not self._bind(capture,sig):
            return False
        if reading is not None:
            if self.channel is None:
                raise ValueError("near channel required")
            factors = self.sites.get(i)
            if factors is None:
                factors = SiteFactors()
            factors.include(self.channel,recipe,reading)
            self.sites[i] = factors
            if getattr(reading,"shape","unassessed") != "unassessed":
                self.assessed.add(patch)
            self._refresh_site(i)
        self.captures[capture] = sig
        if self._compat is not None:
            self._compat.apply(capture,patch,recipe,reading)
            self._compat_snapshot = None
        return reading is not None

    def apply_far(self,capture,patch,quality,report):
        i = self.positions[patch]
        likelihood = far_likelihood(quality,report)
        sig = ("far_spall.v1",patch,quality,report)
        if not self._bind(capture,sig):
            return False
        if likelihood is not None:
            addition = np.log(likelihood)
            self.legacy_far[i] = self.legacy_far.get(i,0.) + addition
            self.far[i] = self.far.get(i,0.) + addition
            self._refresh_site(i)
        self.captures[capture] = sig
        if self._compat is not None:
            self._compat.apply_far(capture,patch,quality,report)
            self._compat_snapshot = None
        return likelihood is not None

    def apply_far_record(self,record):
        if record.get("schema") == "far_spall.v1" and set(record)==FAR_FIELDS:
            return self.apply_far(record["capture_id"],record["patch_id"],record["quality"],record["report"])
        if record.get("schema") != "far_spall.v2" or set(record)!=IMAGE_FIELDS:
            raise ValueError("invalid image-based spall record")
        image,pose = record["image_id"],record["pose"]
        if not isinstance(image,str) or not image or not isinstance(pose,dict):
            raise ValueError("invalid image or camera pose")
        angle = float(pose["azimuth_deg"])
        if not math.isfinite(angle):
            raise ValueError("nonfinite azimuth")
        pose_id = json.dumps(pose,sort_keys=True,allow_nan=False)
        if image in self.images and self.images[image] != pose_id:
            raise ValueError("image bound to conflicting poses")
        patch,q,report = record["patch_id"],record["quality"],record["report"]
        i = self.positions[patch]
        likelihood = far_likelihood(q,report)
        sig = ("far_spall.v2",image,pose_id,patch,q,report)
        cap = record["capture_id"]
        if not self._bind(cap,sig):
            return False
        rows = self.image_rows.setdefault(i,{})
        if image in rows and rows[image][3]!=cap:
            raise ValueError("image/site already bound to another source")
        self.captures[cap] = sig
        self.images[image] = pose_id
        rows[image] = (q,angle,np.log(likelihood) if likelihood is not None else None,cap)
        if likelihood is None:
            return False
        self._compat = None
        self._compat_snapshot = None
        # Rank by quality; equal-quality captures preserve their acquisition order.
        selected = []
        for row in sorted((r for r in rows.values() if r[2] is not None),key=lambda r:-r[0]):
            if all(abs(math.remainder(row[1]-old[1],360.)) >= 30. for old in selected):
                selected.append(row)
        evidence = sum((r[2] for r in selected),np.zeros(2))
        # v1 has no azimuth; retain any independently registered legacy v1 captures.
        if i in self.legacy_far:
            evidence += self.legacy_far[i]
        changed = not np.array_equal(evidence,self.far.get(i))
        if changed:
            self.far[i]=evidence
            self._refresh_site(i)
        return changed

    def apply_bearing(self,capture,column,quality,report):
        g = self.grid
        j = g.column_ids.index(column)
        if not all(t.cfg.get("bearing_evidence") for t in g.tables):
            raise ValueError("bearing evidence disabled in this hypothesis set")
        likelihood = bearing_likelihood(quality,report,*g.bearing)
        sig = ("bearing_slip.v1",column,quality,report)
        if not self._bind(capture,sig):
            return False
        if likelihood is not None:
            self._compat = None
            self._compat_snapshot = None
            log = self.bearing_factors.get(j,0.) + np.log(likelihood)
            f = np.exp(log-log.max())
            self.bearing_factors[j] = log
            slip = g.slip[j]
            self._update_node_factor(("bearing",j),(1.-slip)*f[0]+slip*f[1])
        self.captures[capture] = sig
        return likelihood is not None

    def apply_bearing_record(self,record):
        if set(record)!=BEARING_FIELDS or record["schema"]!="bearing_slip.v1":
            raise ValueError("invalid bearing wire record")
        return self.apply_bearing(record["capture_id"],record["column_id"],record["quality"],record["report"])

    def _posterior(self,mode):
        if mode not in ("fixed","adaptive"):
            raise ValueError("invalid trust mode")
        g = self.grid
        if self._weights is None:
            mass = np.where(self._excluded,-np.inf,self._log)
            peaks = np.maximum.reduceat(mass,g.starts)
            finite_peaks = np.where(np.isfinite(peaks),peaks,0.)
            terms = np.exp(mass-finite_peaks[g.node_group])
            sums = np.add.reduceat(terms,g.starts)
            present = sums > 0
            conditional = terms / np.where(present,sums,1.)[g.node_group]
            with np.errstate(divide="ignore"):
                mix_log = np.log(self.priors*sums) + peaks
            total = np.max(mix_log)
            if not np.isfinite(total):
                raise ValueError("no hypothesis supports this history")
            adaptive = np.exp(mix_log-total)
            adaptive /= adaptive.sum()
            self._weights = dict(adaptive=(conditional*adaptive[g.node_group],adaptive),
                                 fixed=(conditional*self.priors[g.node_group],self.priors)
                                 if np.all(present | (self.priors==0)) else None)
        result = self._weights[mode]
        if result is None:
            raise ValueError("fixed hypothesis with positive weight cannot explain this history")
        return result

    def patch_probabilities(self,mode=None):
        if self._compat is not None:
            return self.snapshot()[mode or self.mode]["patch"]
        return self.post_b @ self._posterior(mode or self.mode)[0]

    def spall_probability(self,patch,mode=None):
        weights,_ = self._posterior(mode or self.mode)
        return float(self.post_s[self.positions[patch]] @ weights)

    def features(self,mode=None):
        if self._compat is not None:
            return self.snapshot()[mode or self.mode]
        g = self.grid
        weights, mixture = self._posterior(mode or self.mode)
        b = self.post_b @ weights
        dirs = np.zeros(3)
        for i,t in enumerate(g.tables):
            part = weights[g.starts[i]:g.starts[i+1]]
            dirs += [part[t.direction==d].sum() for d in DIRECTIONS]
        if dirs.sum():
            dirs /= dirs.sum()
        return dict(patch=b,spall=self.post_s @ weights,joint_exposed=b*self.exposed_if_b,
                    hypothesis_weights=dict(zip(g.names,map(float,mixture))),
                    trust=float(mixture[:-1].sum()),direction=dict(zip(DIRECTIONS,map(float,dirs))))

    def snapshot(self, *, include_branches=False):
        g = self.grid
        if self._compat is not None:
            if self._compat_snapshot is not None and not include_branches:
                return self._compat_snapshot
            output = self._compat.snapshot(include_branches=include_branches)
            for mode in ("fixed","adaptive"):
                val = output[mode]
                if val is not None:
                    val.update(hypothesis_weights={g.names[0]:val["trust"],"F":1-val["trust"]},
                               direction=output["direction"],demand=output["demand"])
            output["hypothesis_weights"]={m:output[m]["hypothesis_weights"] if output[m] else None
                                           for m in ("adaptive","fixed")}
            if not include_branches:
                self._compat_snapshot = output
            return output
        result = {}
        with np.errstate(divide="ignore"):
            by_column = [-np.expm1(np.log1p(-np.clip(self.post_b[cols],0,1)).sum(axis=0))
                         for cols in g.columns]
            any_b = -np.expm1(np.log1p(-np.clip(self.post_b,0,1)).sum(axis=0))
        z = np.concatenate([t.z for t in g.tables])
        for mode in ("adaptive","fixed"):
            weights, mixture = self._posterior(mode)
            physical = weights[:g.starts[-1]]
            normalized = physical/physical.sum() if physical.sum()>0 else None
            fields = self.features(mode)
            fields.update(any=float(any_b @ weights),column_any={k:float(v@weights)
                          for k,v in zip(g.column_ids,by_column)},ranking=rank_patches(self.ids,fields["joint_exposed"]),
                          demand={k:_demand_summary(z[:,j],normalized) for j,k in enumerate(g.column_ids)}
                          if normalized is not None else None)
            result[mode] = fields
        result.update(direction=result["adaptive"]["direction"],demand=result["adaptive"]["demand"],
                      shape_assessed=sorted(self.assessed),engineering_declaration=None,
                      hypothesis_weights={m:result[m]["hypothesis_weights"] for m in ("adaptive","fixed")})
        if include_branches:
            weights,mix=self._posterior("adaptive")
            branches={}
            for i,name in enumerate(g.names):
                if mix[i]==0:
                    branches[name]=None
                    continue
                end=g.starts[i+1] if i+1<len(g.starts) else len(weights)
                sl=slice(g.starts[i],end)
                v=weights[sl]/mix[i]
                branches[name]=dict(patch=self.post_b[:,sl]@v,spall=self.post_s[:,sl]@v,
                                    any=float(any_b[sl]@v))
            result["branches"]=branches
        return result
