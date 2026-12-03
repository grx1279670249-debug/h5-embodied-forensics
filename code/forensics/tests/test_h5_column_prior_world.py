"""Approved conditional generation: actual geometric sampling, no main seeds."""
import copy
import pytest
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry,WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_world import WholeBridgeWorld,MixedWorldConfig
from forensics.sim.h5_column_prior_world import ColumnPriorWorld,in_priority_band,position_weight
from forensics.sim.h5_column_prior_env import ColumnPriorEnv,WholeBridgeConfig

@pytest.fixture(scope='module')
def geometry():return WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))

def test_band_and_density():
    assert [in_priority_band(v,7) for v in (0,1,1.1,3.5,6.49,6.5,7)]==[True,True,False,False,False,True,True]
    assert position_weight('crack',.5,7,'aligned')==3
    assert position_weight('spall',3,7,'aligned')==1
    assert position_weight('crack',.5,7,'reversed')==1
    assert position_weight('spall',3,7,'reversed')==3
    assert position_weight('rust',.5,7,'aligned')==1
    with pytest.raises(ValueError):position_weight('crack',1,7,'hidden_extra')

def test_uniform_reproduces_old_world_and_other_channels(geometry):
    c=MixedWorldConfig(inventory_quality_min=.75);seed=2026110702
    old=WholeBridgeWorld(geometry,seed,config=c).private_snapshot()
    worlds={name:ColumnPriorWorld(geometry,seed,config=c,condition=name).private_snapshot() for name in ('uniform','aligned','reversed')}
    for cid,entry in old['inventory'].items():
        assert entry['instances']==worlds['uniform']['inventory'][cid]['instances']
    for name,w in worlds.items():
        assert w['bearings']==old['bearings'] and w['fixed_bias']==old['fixed_bias']
        for cid,entry in old['inventory'].items():
            rows=w['inventory'][cid]['instances'];assert len(rows)==len(entry['instances'])
            assert [(r['category'],r['attributes'],r['truth_id']) for r in rows]==[(r['category'],r['attributes'],r['truth_id']) for r in entry['instances']]
            if cid.startswith('RAIL'):assert w['inventory'][cid]==entry
            for i,row in enumerate(rows):
                assert row['surface_scope']['classification']=='external'
                surface=geometry.geometry.surface(row['surface_id'])
                assert all(surface.distance_uv(row['uv_m'],other['uv_m'])>=c.inventory_min_centroid_separation_m for other in rows[:i])
        assert w['position_generation_contract']['condition_exposed_to_policy'] is False

def test_condition_does_not_change_public_initial_input(geometry):
    starts=[]
    for name in ('uniform','aligned','reversed'):
        env=ColumnPriorEnv(condition=name,geometry=geometry,config=WholeBridgeConfig(120,12),world_config=MixedWorldConfig(inventory_quality_min=.75))
        starts.append(env.reset(2026110702,episode_id='neutral_fixture_identity'))
    assert starts[0]==starts[1]==starts[2]

def test_private_fixture_not_relabelled_as_natural(geometry):
    c=MixedWorldConfig(inventory_quality_min=.75)
    w=ColumnPriorWorld(geometry,2026110702,config=c,condition='aligned',inventory_overrides={'P2_C1':[]}).private_snapshot()
    assert w['inventory']['P2_C1']['generation']['mode']=='explicit_private_fixture'
    assert w['fixture_overrides']['inventory']=={'P2_C1':[]}
