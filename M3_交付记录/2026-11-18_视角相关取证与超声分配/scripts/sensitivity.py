"""Analytic engineering-assumption checks on a local development decision."""
from dataclasses import replace
from io_study import CONF,OUT,load,csvout,check
from forensics.inference.h5_view_evidence import Channel,Evidence,US_RECIPE,D_MASK

def main():
    c=load(CONF);base=Channel.from_protocol(c);rows=[]
    for tag,model in [("inherited_synthetic_relation",base),
                      ("internal_anomaly_independent_of_buckling",replace(base,internal_if_buckled=base.internal_if_not_buckled))]:
        for prior in (.01,.1,.5):
            state=Evidence({"target":prior},model)
            gain=state.gain("target",US_RECIPE,c["miss_to_false_referral_loss"],c["loss_tie_weight"])
            state.update("target","measured_when_requested",US_RECIPE,"us:abnormal")
            b=state.probability("target")
            if tag=="internal_anomaly_independent_of_buckling":check(abs(b-prior)<1e-12,"independent D cannot change B")
            check(not state.direct_candidates,"US cannot supply visual support")
            for multiplier in (.5,1.,2.):
                cost=c["us_request_s"]+multiplier*(c["us_prep_s"]+c["us_scan_s"]+c["us_processing_s"])
                rows.append(dict(relation=tag,prior_B=prior,B_after_internal_abnormality=b,
                    D_after_internal_abnormality=float(state.weights("target")[D_MASK].sum()),service_cost_factor=multiplier,
                    service_seconds_excluding_travel=cost,synthetic_referral_value_before_scan=gain,
                    value_per_service_second=gain/cost,engineering_confirmation=False))
    csvout(OUT/"ultrasound_assumption_sensitivity.csv",rows)
if __name__=="__main__":main()
