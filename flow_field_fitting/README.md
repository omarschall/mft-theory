# flow_field_fitting

NEF-style low-rank connectivity: random orthogonal **m** encoders, heterogeneous bias **b**,
and **n** decoders fit by ridge regression to a target flow field in **m-defined** latent
coordinates \(\kappa = M^T r\).

Does not modify `core/` or `theory/`; simulation goes through `core.Sample_Activity.sample_activity`
with `input_current=b`.

## Layout

| Module | Role |
|--------|------|
| `blocks.py` | `Block`, `LatentRegion` |
| `connectivity.py` | `LowRankConnectivity`, `build_W` |
| `sampling.py` | `sample_bias`, `sample_orthogonal_m_blocks` |
| `encoding.py` | `rates_at_latent`, `latent_from_rates` |
| `flow_fields.py` | Hopf limit cycle, regions, point sampling |
| `regression.py` | Ridge fit for **n** per block |
| `fit_connectivity.py` | `sample_W_nef`, `sample_W_nef_multiflow` |
| `simulate.py` | `simulate(conn, ...)` wrapper |
| `run_limit_cycle_example.py` | Demo on \([-3,3]^2\) \(\kappa\) space |

## Quick start

From repo root:

```bash
python -m flow_field_fitting.run_limit_cycle_example --no-show
```

```python
from flow_field_fitting import LatentRegion, make_flow_field, sample_W_nef, simulate

region = LatentRegion(low=(-3, -3), high=(3, 3))
flow = make_flow_field("hopf", omega=0.8, alpha=1.0, beta=0.15)
conn = sample_W_nef(N=500, R=2, flow=flow, region=region, spectral_scale=0.9)
x, r = simulate(conn, T_sim=200)
```
