"""Simulate the agent's own four-hypothesis prior plus its independent Gamma fallback.

Acquisitions use the existing private readout service. Parameters for this
sampler come exclusively from the agent belief and its supplied near channel.
"""
import numpy as np

from forensics.inference.h5_hypothesis_set import HypothesisSetBelief, slip_nodes
from forensics.sim.h5_progression_world import ProgressionWorld


class AgentPriorSampler:
    def __init__(self,hypotheses,fallback_weight,channel):
        belief = HypothesisSetBelief(hypotheses,fallback_weight,channel)
        self.grid = belief.grid
        self.channel = channel
        self.priors = belief.priors
        self.rules = []
        for t in self.grid.tables:
            prob = np.exp(t.log_weights)
            self.rules.append((np.cumsum(prob/prob.sum()),slip_nodes(t)))
        first = self.grid.tables[0]
        self.area_shares = [first.areas[idx]/first.areas[idx].sum() for idx in self.grid.columns]

    def draw(self,seed):
        if type(seed) is not int or seed<0:
            raise ValueError("a nonnegative episode seed is required")
        rng = np.random.default_rng(seed)
        g = self.grid
        h = int(rng.choice(len(self.priors),p=self.priors))
        if h < len(g.tables):
            table = g.tables[h]
            cdf,sliding = self.rules[h]
            k = min(int(np.searchsorted(cdf,rng.random())),len(cdf)-1)
            b = rng.random(len(g.ids)) < table.p_B[k]
            s = b | (rng.random(len(g.ids)) < table.p_Sprime[k])
            flags = sliding[k]
            direction = str(table.direction[k])
            z = table.z[k]
        else:
            b = np.zeros(len(g.ids),bool)
            s = np.zeros_like(b)
            for j,(idx,shares) in enumerate(zip(g.columns,self.area_shares)):
                b[idx] = rng.random(len(idx)) < -np.expm1(-rng.exponential()*shares)
                s[idx] = b[idx] | (rng.random(len(idx)) < g.fallback_spall_only[j])
            flags = rng.random(len(g.columns)) < g.fallback_slip
            direction,z = None, [None]*len(g.columns)
        e = rng.random(len(g.ids)) < np.where(b,g.exposure[2],np.where(s,g.exposure[1],g.exposure[0]))
        ch = self.channel
        coin = rng.random((4,len(g.ids)))
        lip = np.where(coin[0]<ch.lip_probability/2,1,np.where(coin[0]<ch.lip_probability,2,0))
        mimic = np.where(coin[1]<ch.mimic*ch.mimic_global_fraction,2,np.where(coin[1]<ch.mimic,1,0))
        internal = coin[2] < np.where(b,ch.internal_if_buckled,ch.internal_if_not_buckled)
        contact = coin[3] >= ch.contact_failure
        states = np.stack((b,e,lip,mimic,internal,contact),axis=1).astype(int).tolist()
        cells = {p:dict(b=bool(row[0]),s=bool(s[i]),e=bool(row[1]),m=row[3],view_state=tuple(row))
                 for i,(p,row) in enumerate(zip(g.ids,states))}
        world = ProgressionWorld.__new__(ProgressionWorld)
        world._seed,world._channel,world._cells,world._reports = seed,ch,cells,{}
        cols = [dict(column_id=cid,z=None if z[j] is None else float(z[j]),slip=bool(flags[j]),
                     cells={g.ids[i]:cells[g.ids[i]] for i in g.columns[j]})
                for j,cid in enumerate(g.column_ids)]
        world._private = dict(schema="h5.wp1b.agent-prior-world.v1",seed=seed,hypothesis=g.names[h],
                              direction=direction,columns=cols)
        return world
