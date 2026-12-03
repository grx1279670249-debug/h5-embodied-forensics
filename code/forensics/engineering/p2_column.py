"""Read the nominal engineering profile shared by the two P2 columns."""

import json
import math
from pathlib import Path


_DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / 'configs/buckling/p2_column_engineering.json'


def _positive(mapping, key):
    value = mapping[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{key} must be a positive finite number')
    return value


def load_p2_column_engineering(geometry, profile_path=None) -> dict:
    """Validate a profile against both live column shells and derive single-column quantities."""
    path = _DEFAULT_PROFILE if profile_path is None else Path(profile_path)
    profile = json.loads(path.read_text(encoding='utf-8'))
    if profile['schema_version'] != 'h5.p2_column_engineering.v1':
        raise ValueError('unsupported P2 column engineering schema')
    for key in ('profile_id', 'geometry_revision'):
        if not isinstance(profile[key], str) or not profile[key].strip():
            raise ValueError(f'{key} must be a nonempty string')
    if profile['component_ids'] not in (['P2_C1', 'P2_C2'], ['P2_C2', 'P2_C1']):
        raise ValueError('engineering profile must cover both P2_C1 and P2_C2')
    if profile['geometry_revision'] != getattr(geometry.config, 'geometry_revision', None):
        raise ValueError('P2 column engineering profile does not match the geometry revision')

    section = profile['section']
    diameter_m = _positive(section, 'diameter_m')
    height_m = _positive(section, 'clear_height_m')
    for component_id in profile['component_ids']:
        try:
            shell = geometry.surface(f'{component_id}:shell')
        except (KeyError, StopIteration) as exc:
            raise ValueError(f'missing column shell for {component_id}') from exc
        if (shell.kind != 'cylinder' or shell.component_id != component_id
                or not math.isclose(2 * shell.radius, diameter_m, rel_tol=0, abs_tol=1e-9)
                or not math.isclose(shell.height, height_m, rel_tol=0, abs_tol=1e-9)):
            raise ValueError(f'{component_id} geometry differs from its engineering profile')

    axial_ratio = _positive(section, 'nominal_axial_load_ratio')
    stated_spiral_ratio = _positive(section, 'volumetric_spiral_ratio')
    if section['axial_reference'] != 'N_base / (Ag * fcd)':
        raise ValueError('unsupported axial load ratio definition')
    materials = profile['materials']
    for key in ('concrete_grade', 'spiral_steel_grade'):
        if not isinstance(materials[key], str) or not materials[key].strip():
            raise ValueError(f'{key} must be a nonempty material grade')
    design_strength = _positive(materials, 'concrete_axial_design_strength_mpa')
    _positive(materials, 'concrete_axial_characteristic_strength_mpa')
    _positive(materials, 'spiral_tensile_design_strength_mpa')

    bars = profile['reinforcement']
    if bars['extent'] != 'uniform_full_clear_height' or bars['longitudinal_layout'] != 'uniform_circumferential':
        raise ValueError('this profile requires uniform reinforcement over the full clear height')
    count = _positive(bars, 'longitudinal_bar_count')
    if type(count) is not int:
        raise ValueError('longitudinal_bar_count must be an integer')
    longitudinal_bar_mm = _positive(bars, 'longitudinal_bar_diameter_mm')
    spiral_bar_mm = _positive(bars, 'spiral_bar_diameter_mm')
    pitch_mm = _positive(bars, 'spiral_pitch_mm')
    cover_mm = _positive(bars, 'cover_to_spiral_outer_face_mm')
    diameter_mm = diameter_m * 1000
    core_mm = diameter_mm - 2 * cover_mm - spiral_bar_mm
    if core_mm <= 0:
        raise ValueError('cover and spiral diameter leave no positive core diameter')
    spiral_area = math.pi * spiral_bar_mm**2 / 4
    spiral_ratio = 4 * spiral_area / (core_mm * pitch_mm)
    # The five-decimal fraction in the profile corresponds to 0.001 percentage point.
    if not math.isclose(stated_spiral_ratio, spiral_ratio, rel_tol=0, abs_tol=0.5e-5):
        raise ValueError('volumetric_spiral_ratio disagrees with the spiral dimensions')

    area_m2 = math.pi * diameter_m**2 / 4
    profile['derived'] = {
        'gross_area_m2': area_m2,
        'axial_force_kn': axial_ratio * design_strength * 1000 * area_m2,
        'spiral_centerline_diameter_mm': core_mm,
        'spiral_bar_area_mm2': spiral_area,
        'volumetric_spiral_ratio': spiral_ratio,
        'longitudinal_reinforcement_ratio': count * (longitudinal_bar_mm / diameter_mm)**2,
    }
    return profile
