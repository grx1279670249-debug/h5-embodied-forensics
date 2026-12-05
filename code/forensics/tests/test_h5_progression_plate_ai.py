from forensics.evaluation.h5_progression_plate import plate_model
from forensics.evaluation.h5_progression_plate_ai import exclusion, score_stage


def test_mixed_stage_uses_same_comparison_set_and_blind_scores():
    specimen = dict(unit_id="fixture", split="fixture", loading="uniaxial", face_sectors_deg={
        "E":[-45,45], "N":[45,135], "W":[135,225], "S":[225,315]},
        mechanics=dict(diameter_m=1., height_m=5., shear_span_m=5., axial_ratio=.08,
                       spiral_ratio=.008, concrete_strength_mpa=35., spiral_yield_mpa=430.,
                       longitudinal_yield_mpa=400., bar_diameter_mm=25., spiral_pitch_mm=100.))
    rows = [dict(unit_id="fixture", state="stage", face=f, band="H1", source_sha256s=f,
                 spall="不可判", spall_extent="不可判", buckled=v)
            for f, v in [("N", "是"), ("E", "否"), ("S", "不可判"), ("W", "不可判")]]
    scored = score_stage(rows, specimen, plate_model(specimen), "fixture")
    assert (scored['n'], scored['m'], scored['unknown']) == (2, 1, 2)
    assert scored['discriminating']
    assert scored['scores']['mechanics_only'] == scored['scores']['mechanics_plus_spall']
    assert scored['scores']['random_expected']['top1'] == .5


def test_all_positive_assessed_zones_cannot_discriminate():
    rows = [dict(unit_id='fixture', state='stage', face='E', band=band, source_sha256s='one',
                 spall='是', spall_extent='>50%', buckled=label)
            for band, label in [('H1','是'), ('H2','不可判')]]
    scored = score_stage(rows, None, None, 'fixture')
    assert not scored['discriminating'] and scored['n'] == scored['m'] == 1
    assert 'mechanics_only' not in scored['scores']
    assert all(v['first'] == 1 for v in scored['scores'].values())


def test_ai_source_and_repair_exclusions():
    row = dict(status='reviewed', prior_demo_exposure='0', source_issue='',
               state='pre-repair', verified='0', ai_reviewed='1')
    assert exclusion(row) == 'included'
    assert exclusion(dict(row, source_issue='suspected_same_view', state='R-test')) == 'flagged_source'
    assert exclusion(dict(row, prior_demo_exposure='1')) == 'prior_demo'
    assert exclusion(dict(row, state='R-test')) == 'repaired'
    assert exclusion(dict(row, status='withheld')) == 'withheld'
