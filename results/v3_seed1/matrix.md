# Win rates against 3 copies of each opponent

Each cell: win rate (95% Wilson CI). An agent as strong as its opponents wins 25%.

| candidate | vs 3x F | vs 3x AB |
|---|---|---|
| IL:/opt/ml/checkpoints/V3s1/policy.pt | 35% (33%-37%) | 26% (24%-28%) |
| LA:/opt/ml/checkpoints/V3s1/policy.pt:0.25 | 43% (41%-45%) | 33% (30%-35%) |
| TS:/opt/ml/checkpoints/V3s1/policy.pt:0.25:8:3 | 46% (44%-49%) | 35% (33%-37%) |

Games per cell: 1600. Seed: 235. Python 3.12.10. Made 2026-12-01.
