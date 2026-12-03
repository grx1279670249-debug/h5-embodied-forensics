# H5 provenance fixtures v1

These are synthetic record-level source and projection counterexamples. They
do not execute robot actions, call a simulator, generate images, or claim real
sensor captures. Acquisition records explicitly use `basis=simulated`; their
times and poses are unknown. Execution costs are null, never fabricated zero.

`base_payload.json` preserves the complete 144-patch public prior/model from the
frozen numerical baseline, with an empty report history. The old fifteen-case
package is not edited. `old_fixture_integrity.json` records every old file hash.

`cases/` contains ordered deliveries and predetermined checkpoints. Digests
refer only to the provided UTF-8 descriptor text files, not to imaginary image
bytes. Different acquisitions may use the same descriptor digest; descendants
may use different digests while retaining their original acquisition lineage.

The runner records every receive result, projection, audit, and snapshot list.
Only a few declared ready checkpoints request posterior evaluation. Their
posteriors are compared with direct inference from the same base and the
predetermined expected report meanings. No stopping threshold or effect claim
is introduced. Pending/conflicting/out-of-scope projections are not inferred.

From the `code/` directory using the approved project Python environment:

```bash
python -m forensics.scripts.h5_provenance_delivery --output /path/to/new/output
```

The output directory must be new. See `manifest.json` for case coverage and
checks; these constructed cases are not prevalence or error-rate samples.
