# Related work

Found by two quick web searches on 2026-12-13. Not exhaustive: Chain-of-Experts, OR-LLM-Agent and other
CVXPY-specific repositories were not searched.

## Projects
| Project | What it does | How it differs from this one |
|---|---|---|
| [OptiChat](https://github.com/li-group/OptiChat) ([paper](https://pubsonline.informs.org/doi/full/10.1287/ijds.2025.0074)) | GPT-4 chatbot that finds the minimal set of conflicting constraints and explains them in plain language. | Starts from an existing Pyomo model; uses Gurobi's IIS; does not build the model from text; not CVXPY. |
| [OptiMUS](https://github.com/teshnizi/OptiMUS) ([v0.2 paper](https://ar5iv.labs.arxiv.org/html/2310.06116), [v0.3 paper](https://arxiv.org/html/2407.19633v3)) | Turns natural-language descriptions into LP/MILP models and solver code; writes tests, debugs, checks solutions. Ships the NLP4LP benchmark. | Targets MIP solvers, not CVXPY; no infeasibility explanation seen. |

## Papers
- [Diagnosing Infeasible Optimization Problems Using Large Language Models](https://arxiv.org/abs/2308.12923)
- [A Human-on-the-Loop Optimization Autoformalism Approach for Sustainability](https://arxiv.org/pdf/2308.10380):
  generates optimization code from text with a human in the loop. It chose SciPy over CVXPY because SciPy is far more common on GitHub.

## Where this project differs
- Uses CVXPY, which looks rare in this area.
- Adds a spec-confirmation step before any code is generated.
- Explains infeasibility with slack variables rather than an IIS.
- Warns when generated code silently relaxes a hard constraint.
