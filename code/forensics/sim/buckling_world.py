"""Private static local events, observability and shared error generation.

All numbers are synthetic development assumptions. Public priors share latent
propensities with events, but are not generated from sampled event outcomes.
"""
from dataclasses import dataclass, asdict
import math
from forensics.sim.bridge_damage import rng_for


@dataclass(frozen=True)
class WorldConfig:
    expected_events: float = .9
    priority_multiplier: float = 2.
    exposure_probability: float = .55
    internal_given_buckling: float = .75
    internal_without_buckling: float = .18
    persistent_mimic_probability: float = .04
    contact_failure_probability: float = .10
    source_degraded_probability: float = .15
    visual_sensitivity: float = .90
    visual_false_positive: float = .02
    ultrasound_sensitivity: float = .80
    ultrasound_false_positive: float = .10
    prior_logit_noise: float = .6

    def __post_init__(self):
        for k, v in asdict(self).items():
            if not math.isfinite(v) or v < 0:
                raise ValueError('invalid world parameter: ' + k)
            if k not in {'expected_events', 'priority_multiplier', 'prior_logit_noise'} and v > 1:
                raise ValueError('probability outside [0,1]: ' + k)
        if self.priority_multiplier <= 0:
            raise ValueError('positive spatial weight required')


def generate_world(task, seed, cfg, prior_mode='informative'):
    if prior_mode not in {'informative', 'uniform', 'miscalibrated'}:
        raise ValueError('unknown prior mode')
    latent = rng_for(seed, 'buckling_latent').uniform(.5, 1.5)
    patches = task['patches']
    weights = [p['area_m2'] * (1 + (cfg.priority_multiplier - 1) * p['priority_overlap'])
               for p in patches]
    intensities = [cfg.expected_events * latent * w / sum(weights) for w in weights]
    event_probabilities = [-math.expm1(-v) for v in intensities]
    cells = {}; prior = []
    for index, (patch, p) in enumerate(zip(patches, event_probabilities)):
        pid = patch['id']; r = rng_for(seed, 'buckling_event', pid)
        buckled = r.random() < p
        cells[pid] = dict(patch_id=pid, component_id=task['component_id'], buckled=buckled,
            exposed=rng_for(seed, 'exposure', pid).random() < cfg.exposure_probability,
            internal_damage=rng_for(seed, 'internal', pid).random() < (
                cfg.internal_given_buckling if buckled else cfg.internal_without_buckling),
            persistent_mimic=rng_for(seed, 'mimic', pid).random() < cfg.persistent_mimic_probability,
            contact_ok=rng_for(seed, 'contact', pid).random() >= cfg.contact_failure_probability)
        # Spatially wrong plus globally biased propensity, never inverse labels.
        base = (event_probabilities[-index-1] * 2.5 if prior_mode == 'miscalibrated' else p)
        if prior_mode == 'uniform':
            # Fixed uniform intensity per unit area, independent of this
            # episode's latent risk. It is not a noiseless risk oracle.
            base = -math.expm1(-cfg.expected_events * patch['area_m2'] /
                              sum(patch_row['area_m2'] for patch_row in patches))
        base = min(.98, max(.0001, base))
        noise = 0. if prior_mode == 'uniform' else rng_for(seed, 'buckling_prior', pid).gauss(0, cfg.prior_logit_noise)
        logit = max(-12., min(12., math.log(base / (1-base)) + noise))
        prior.append(dict(patch_id=pid, event_probability=1 / (1 + math.exp(-logit))))
    private = dict(schema_version='buckling_private.v1', seed=seed,
        prior_condition=prior_mode, time_semantics=task['time_semantics'], cells=cells,
        source_degraded={m:rng_for(seed, 'source_degraded', m).random() < cfg.source_degraded_probability
                         for m in ('visual', 'ultrasound')},
        generation_config=asdict(cfg), audits=[])
    public_prior = dict(schema_version='buckling_prior.v1', entries=prior,
        source_kind='declared_synthetic_prior', source_record_id='synthetic_response_record',
        calibrated=False, interpretation='local_event_propensity_not_observed_damage')
    return private, public_prior


def observe_cell(cell, modality, quality, cfg, degraded, seed, action_id, occurrence):
    """Return a noisy report and an independent audit flag; no truth IDs emitted."""
    if modality == 'visual' and not cell['exposed']:
        return 'indeterminate', False, 'direct_morphology_unavailable'
    if modality == 'ultrasound' and not cell['contact_ok']:
        return 'indeterminate', False, 'contact_quality_insufficient'
    r = rng_for(seed, 'buckling_report', modality, cell['patch_id'], action_id, occurrence)
    if modality == 'visual':
        if cell['persistent_mimic']:
            outcome = 'buckling_cue'  # stable false morphology is deliberately possible
        else:
            sensitivity = cfg.visual_sensitivity * quality * (.4 if degraded else 1.)
            false_positive = min(1., cfg.visual_false_positive * (4 if degraded else 1))
            positive = r.random() < (sensitivity if cell['buckled'] else false_positive)
            outcome = 'buckling_cue' if positive else ('suspected' if r.random() < .1 else 'local_no_detection')
        return outcome, True, 'synthetic_direct_morphology'
    sensitivity = cfg.ultrasound_sensitivity * quality * (.5 if degraded else 1.)
    false_positive = min(1., cfg.ultrasound_false_positive * (3 if degraded else 1))
    positive = r.random() < (sensitivity if cell['internal_damage'] else false_positive)
    return ('internal_abnormality' if positive else 'local_no_anomaly'), True, 'synthetic_internal_response'
