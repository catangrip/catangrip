# Win rates against 3 copies of each opponent

Each cell: win rate (95% Wilson CI). An agent as strong as its opponents wins 25%.

| candidate | vs 3x F | vs 3x AB |
|---|---|---|
| IL:runs/gnn_il_f4_v2_128x4/best.pt | 23% (21%-25%) | 17% (16%-19%) |
| LA:runs/gnn_il_f4_v2_128x4/best.pt:0.25 | 32% (29%-34%) | 22% (20%-24%) |
| TS:runs/gnn_il_f4_v2_128x4/best.pt:0.25:8:3 | 37% (34%-39%) | 25% (23%-27%) |
| IL:/opt/ml/input/data/dataset/V3/policy.pt | 41% (39%-44%) | 28% (26%-30%) |
| LA:/opt/ml/input/data/dataset/V3/policy.pt:0.25 | 44% (41%-46%) | 32% (30%-35%) |
| TS:/opt/ml/input/data/dataset/V3/policy.pt:0.25:8:3 | 45% (43%-48%) | 39% (36%-41%) |
| F | 27% (24%-29%) | 15% (14%-17%) |
| AB | 34% (32%-36%) | 26% (24%-29%) |

Games per cell: 1600. Seed: 235. Python 3.12.10. Made 2026-12-01.
