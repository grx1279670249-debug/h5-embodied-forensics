# H5 offline numerical fixtures v1

Frozen after the user approved the offline execution specification on 2026-10-19.
These files are mathematical inputs, not records of executed robot actions.

- `public/`: 15 neutral input files. Only these dictionaries enter inference.
- `private/`: private design mappings, complete-scope event designs, and planned
  evidence expectations. These are not actual acquisition audits.
- `manifest.json`: file locations and SHA-256 digests; no truth enters inference.
- `provenance.json`: source hashes, public geometry selection, and scope limits.

All 144 patch areas and structural probabilities retain the canonical decimal
text of the approved candidate. Do not regenerate or round them. Six private
pair groups have byte-identical public inputs. Other identical report histories
are also possible; none count as independent sampled episodes.

Run from `code/` with the project's approved Python environment:

```bash
python -m forensics.scripts.h5_offline_delivery --output /path/to/new/output
```

The output directory must not already exist. Every case and prefix, including
the empty prefix, is computed independently by the main, refined, Decimal-60,
and Decimal-80 paths. Report termination is not a stopping decision. No action
costs, execution IDs, simulated episodes, or task completion claims are made.
