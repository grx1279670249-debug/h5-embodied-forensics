"""Execute a shared capture policy until a frozen single-column rule terminates the order."""
from time import perf_counter

from forensics.policies.h5_column_stop import decision


class StoppedInspection:
    """Collector.step is the only acquisition entry. observe receives an already executed public event."""
    def __init__(self, collector, observe, cutoff, budget_s, initialization_s=0.):
        self.collector=collector
        self.observe=observe
        self.cutoff=cutoff
        self.budget_s=budget_s
        self.judge_s=initialization_s
        self.terminal=None
        self.proposal=None
        self.time_s=0.

    def step(self):
        if self.terminal is not None:
            raise RuntimeError("inspection already ended")
        event=self.collector.step(extra_s=self.judge_s)
        if event is None:
            self.time_s=min(self.budget_s,self.collector.end_clock+self.judge_s)
            self.terminal=self.collector.end_reason if self.time_s<self.budget_s else "budget"
            return None
        start=perf_counter()
        try:
            proposal=self.observe(event)
        except ValueError as error:
            # Keep the executed receipt and hand off a history the registered model cannot interpret.
            proposal={"transfer":"uninterpretable_public_history","detail":str(error)}
        outcome=decision(proposal,self.cutoff)
        self.judge_s+=perf_counter()-start
        ready=event["common_s"]+self.judge_s
        self.time_s=min(self.budget_s,ready)
        if ready>self.budget_s:
            self.terminal="budget"
        elif outcome!="continue":
            self.terminal=outcome
            self.proposal=proposal
        return event
