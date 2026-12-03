"""Separate inference-prior views of the same executed public evidence.

An assumption view never creates a processing result, report or acquisition.
The original ledger/projection identity is retained as its evidence parent;
the changed prior receives a separately named inference identity. This allows
selection-prior x reporting-prior ablations without exchanging future reports.
"""
from __future__ import annotations
import copy
import hashlib
import json

from forensics.inference.h5_contract import InputError
from forensics.inference.h5_model_a_contract import validate_payload
from forensics.inference.h5_model_a import infer
from forensics.evidence.h5_model_a_provenance import make_profile, VERSION as LEDGER_VERSION


VERSION='h5.executed_evidence_assumption_view.v1'


def _canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _sha(value):return hashlib.sha256(_canonical(value)).hexdigest()


def _require(value,message):
    if not value:raise InputError(message)


class PairedBeliefView:
    def __init__(self,reporting_base_payload):
        validate_payload(reporting_base_payload)
        _require(not reporting_base_payload['reports'],'reporting base must start without evidence')
        self._base_bytes=_canonical(reporting_base_payload)
        self._cache={}

    def project(self,source):
        """Return a detached reporting assumption view or an immutable alias.

        Only a ready current public snapshot is eligible. Original report IDs,
        capture roots, R/Y values, quantities and costs are preserved. The
        factual ledger remains the original source; this is inference only.
        """
        _require(isinstance(source,dict) and source.get('status')=='ready' and source.get('current') is True
            and not source.get('execution_gate') and source.get('posterior',{}).get('status')=='ok',
            'a current ready executed-evidence snapshot is required')
        projection=source.get('projection',{})
        _require(projection.get('status')=='ready','source projection blocked')
        payload=projection.get('payload');validate_payload(payload)
        selected=projection.get('selected')
        _require(isinstance(selected,list) and len(selected)==len(payload['reports']),'source report bindings differ')
        by_id={r['id']:r for r in payload['reports']}
        _require(len(by_id)==len(payload['reports']),'duplicate report identity')
        expected_projection=_sha(dict(schema=LEDGER_VERSION,scope_ref='P2_C1:grid.v1',
                                      profile=make_profile(payload),payload=payload))
        _require(projection.get('schema_version')==LEDGER_VERSION
                 and projection.get('projection_id')==expected_projection,
                 'source must be the original bound factual-ledger projection')
        seen=set();roots=set()
        for item in selected:
            report=item['report'];rid=report['id']
            _require(rid not in seen and report==by_id.get(rid),'source selected report was altered')
            seen.add(rid)
            unit=item.get('unit')
            _require(isinstance(unit,(list,tuple)) and len(unit)==4
                and isinstance(unit[0],(list,tuple)) and len(unit[0])==1
                and isinstance(unit[0][0],str) and bool(unit[0][0])
                and unit[1]=='P2_C1:grid.v1' and unit[2]==report['patch_id']
                and unit[3]=='buckling_presence','one matching capture-root proposition required')
            key=(unit[0][0],unit[2],report['source_group'])
            _require(key not in roots and rid=='prov:'+_sha(unit),'duplicate or unbound capture-root report')
            roots.add(key)
        base=json.loads(self._base_bytes)
        for key in ('schema_version','scope','model','observation_model'):
            _require(base[key]==payload[key],'paired views may change only the prior, not scope or likelihood')
        if base['prior']==payload['prior']:
            return source
        target=copy.deepcopy(base);target['reports']=copy.deepcopy(payload['reports'])
        validate_payload(target)
        identity=_sha(target)
        if identity not in self._cache:
            self._cache[identity]=json.loads(_canonical(infer(target)))
        posterior=copy.deepcopy(self._cache[identity])
        _require(posterior['status']=='ok','reporting inference failed')
        result=copy.deepcopy(source)
        original_id=projection['projection_id']
        binding=dict(schema_version=VERSION,kind='inference_prior_view_not_new_evidence',
            source_projection_id=original_id,source_payload_sha256=_sha(payload),
            source_prior_sha256=_sha(payload['prior']),reporting_prior_sha256=_sha(base['prior']),
            reporting_payload_sha256=identity,created_reports=0,created_acquisitions=0,
            actual_report_content_unchanged=True)
        result['projection'].update(payload=target,source_projection_id=original_id,
            projection_id='assumption:'+identity,inference_assumption_binding=binding)
        result.update(schema_version=VERSION,posterior=posterior,
            snapshot_id='assumption_snapshot:'+identity,current=True,status='ready',
            inference_assumption_binding=binding)
        return result
