# Documentation

The paper ([`catangrip_paper.pdf`](catangrip_paper.pdf)) and poster ([`catangrip_poster.pdf`](catangrip_poster.pdf))
summarize the project. These docs are the full experiment record behind them, one per topic, in the
order the agent was built:

| Doc | What it covers |
|---|---|
| [`data.md`](data.md) | The datasets: how games are generated, the format, the splits |
| [`evaluation.md`](evaluation.md) | How agents are evaluated, the built-in bots, baseline win rates |
| [`imitation.md`](imitation.md) | Imitation learning: the trainer, MLP, CNN and GNN networks, more data |
| [`search.md`](search.md) | Searching with the learned value: one-move lookahead (`LA`) and turn search (`TS`) |
| [`reinforcement_learning.md`](reinforcement_learning.md) | PPO: from the MLP to the GNN, the V1-V3 variants, the table sweep |
| [`final_results.md`](final_results.md) | The paper's main table: every stage on the same fresh games |

`figures/` holds the paper's figures, made by `scripts/figures/report_figures.py` from `results/`.

Only the four models in `models/` are published. Some experiments here used other checkpoints (the
milestone MLPs, the CNNs, PPO runs B, E, V1 and V2); their results are kept, but their weights are not
included.
