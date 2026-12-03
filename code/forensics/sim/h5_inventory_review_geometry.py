"""Public estimated-target view queries, reusable without a private world."""
from forensics.evidence.h5_mixed_ledger import clone,sha
from forensics.state.h5_inventory_review import freeze_public_target,review_template_points,OPPORTUNITY_VERSION

def target_opportunity(geometry,target,action_id,occluders=()):
    tid=target['task_id'];minimum=geometry.tasks[tid]['quality_min_inclusive'];points=[]
    for uv in review_template_points(target,geometry.surfaces[target['surface_id']]):
        status,q=geometry.inventory_point_quality(action_id,uv,occluders)
        points.append(dict(uv_m=uv,status=status,quality=q))
    return dict(schema_version=OPPORTUNITY_VERSION,task_id=tid,action_id=action_id,quality_min=minimum,
        centre=points[0],template_points=points,template_all_qualified=all(
            row['status']=='observed' and row['quality'] is not None and row['quality']>=minimum for row in points))

class ReviewOpportunityProvider:
    def __init__(self,geometry):
        self.geometry=geometry;self.catalog_sha256=geometry.public_catalog()['catalog_sha256'];self._cache={}
    def query(self,snapshot):
        rows=[]
        if not snapshot.get('current'):return rows
        for tid,task in snapshot['typed_state']['tasks'].items():
            if task['task_kind']!='inventory' or not task['current']:continue
            for track in task['tracks']:
                if not track['current']:continue
                target=freeze_public_target(snapshot,tid,track['track_id'])
                key=sha(dict(task_id=tid,uv_m=target['uv_m'],position_std_m=target['position_std_m'],geometry_catalog_sha256=self.catalog_sha256))
                if key not in self._cache:
                    opportunities={}
                    for aid in self.geometry.tasks[tid]['action_ids']:
                        status,q=self.geometry.inventory_point_quality(aid,target['uv_m'])
                        if status=='observed' and q is not None and q>=self.geometry.tasks[tid]['quality_min_inclusive']:
                            opportunities[aid]=target_opportunity(self.geometry,target,aid)
                    self._cache[key]=opportunities
                for aid,op in sorted(self._cache[key].items()):
                    rows.append(dict(target_track_id=track['track_id'],target_snapshot_id=target['target_snapshot_id'],opportunity=clone(op)))
        return rows
