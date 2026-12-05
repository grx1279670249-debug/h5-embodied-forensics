import pytest
from forensics.evaluation.h5_progression_plate import evaluate_a4, rank_test_plate_zones


def fixture():
    specimen = dict(unit_id="fixture", split="synthetic", loading="uniaxial", face_sectors_deg={
        "E":[-45,45], "N":[45,135], "W":[135,225], "S":[225,315]},
        mechanics=dict(diameter_m=1., height_m=5., shear_span_m=5., axial_ratio=.08,
                       spiral_ratio=.008, concrete_strength_mpa=35., spiral_yield_mpa=430.,
                       longitudinal_yield_mpa=400., bar_diameter_mm=25., spiral_pitch_mm=100.))
    rows = [dict(verified="1", unit_id="fixture", state="stage", face=f, band=b, file_ids=f"{f}-{b}",
                 spall="是" if f=="E" and b=="H1" else "否", spall_extent="<25%",
                 buckled="是" if b=="H1" and f in "EW" else "否")
            for f in ("E","N","W","S") for b in ("H1","H2")]
    return specimen, rows


def test_a4_blinding_and_multiple_positive_random_reference():
    specimen, rows = fixture()
    unverified = dict(rows[0], verified="0", spall="否")
    rank = rank_test_plate_zones(rows, specimen)
    masked = [{k:v for k,v in row.items() if k not in ("buckled","spall_extent")} for row in rows]
    assert rank == rank_test_plate_zones(masked+[unverified], specimen)
    report = evaluate_a4(rows+[unverified], {"fixture":specimen})
    a = report["stages"][0]
    assert (a["n"], a["m"]) == (8,2)
    assert a["methods"]["random"]["top2"] == pytest.approx(1 - 15/28)
    assert a["methods"]["random"]["first"] == 3
    assert report["metrics"]["progression"]["estimates"]["first"] >= 1


def test_no_verified_rows_and_unknown_outcome():
    assert evaluate_a4([{"verified": "0"}], {})["metrics"]["progression"]["estimates"] is None
    specimen, rows = fixture()
    for r in rows:
        r["buckled"] = "不可判"
    scored = evaluate_a4(rows, {"fixture":specimen})["stages"][0]
    assert scored["n"] == 0 and scored["unknown"] == len(rows)
    assert not scored["methods"]

def test_same_photo_cannot_supply_four_independent_far_observations():
    specimen, rows = fixture()
    for row in rows:
        row["file_ids"] = row["face"]
    ranked = rank_test_plate_zones(rows, specimen)["stage"]
    assert len(ranked["far_targets"]) == 4
    assert len(ranked["ranking"]) == 8
