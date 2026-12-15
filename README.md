# ShiftSolver

**A workforce shift scheduler where an ML model forecasts demand, a constraint solver (Google OR-Tools CP-SAT) builds a roster that is mathematically verified to break no hard rule, and LangGraph walks the manager through resolving conflicts when rules contradict each other.**

**Live demo: https://shiftsolver.streamlit.app**

![CI](https://github.com/Aryansonune/shiftsolver/actions/workflows/ci.yml/badge.svg)


## Demo

<img src="https://github.com/user-attachments/assets/304f07ba-d725-4849-9bdc-250418da006d" width="800" alt="1. Forecast chart, policy panel and the staff messages box">

*1. Forecast chart, policy panel and the staff messages box*

<img src="https://github.com/user-attachments/assets/83667b62-00f8-4890-9e8c-ab3f4e24cfd5" width="800" alt="2. Verified roster: green badge, `0 Rule Violations`, per-person grid">

*2. Verified roster: green badge, `0 Rule Violations`, per-person grid*

<img src="https://github.com/user-attachments/assets/b49d84d5-0b81-428b-b1bf-fd8d9405cbbc" width="800" alt="3. Conflicting rules: red `INFEASIBLE` badge with the minimal conflict">

*3. Conflicting rules: red `INFEASIBLE` badge with the minimal conflict*

<img src="https://github.com/user-attachments/assets/92ce1cd7-ac73-4c8e-b65f-f18458c5c801" width="800" alt="4. Verified options the manager can pick from">

*4. Verified options the manager can pick from*

<img src="https://github.com/user-attachments/assets/7e2eb7a6-183d-422e-8383-8617ee44e31f" width="800" alt="5. After choosing an option: re-solved, re-verified, green again">

*5. After choosing an option: re-solved, re-verified, green again*

## Results

| What | Result |
|---|---|
| Demand forecast error (MAE, 8-week backtest) | **56.8** vs 72.5 for the seasonal-naive baseline (-21.6%) |
| Demand forecast error (RMSE) | **89.3** vs 119.9 (-25.5%) |
| Sample roster | 30 staff, 120 shifts, **0 rule violations**, payroll Rs 129,600 |
| Every roster | re-checked by an independent verifier, not just the solver |
| Impossible request | solver reports `INFEASIBLE` and names the 21 rules that clash |
| Resolution options | each one re-solved and verified before it is offered (e.g. Rs 129,680 or Rs 120,080) |

## Why

Managers build rosters in spreadsheets and still end up with double-bookings, missed rest periods and blown budgets. An LLM asked to write a roster can't guarantee validity either. ShiftSolver pairs:

1. **Forecasting**: a gradient-boosted model predicts hourly demand and converts it to required headcount per shift.
2. **Solving**: CP-SAT returns a roster with a proof of status (`OPTIMAL`/`FEASIBLE`) or reports `INFEASIBLE` with the conflicting rules.
3. **Orchestration**: LangGraph pauses on conflicts, offers solver-verified tradeoff options, and re-solves after the manager chooses.

## Architecture

```
Raw staff messages ─► Constraint translator ─► typed, validated constraints ─┐
(rule-based; optional LLM)                                                   │
Hourly history ─► Forecaster ─► required headcount per shift ────────────────┤
                                                                             ▼
                                              CP-SAT solver ──OPTIMAL/FEASIBLE──► verified roster
                                                    │
                                               INFEASIBLE
                                                    ▼
                                  conflict core (minimized) ─► tradeoff options
                                                    ▼
                                      manager picks one (interrupt) ─► re-solve
```

## Roadmap

- [x] **Phase 0**: Project skeleton, CI, pre-commit
- [x] **Phase 1**: Forecaster + backtest vs seasonal-naive baseline
- [x] **Phase 2**: Typed constraint schema + CP-SAT model (hard rules, soft goals)
- [x] **Phase 3a**: Minimal conflict extraction (delivered with the Phase 2 solver)
- [x] **Phase 3b**: Tradeoff options, computed and re-verified by the solver
- [x] **Phase 4**: Natural-language translator (rule-based, no API key; LLM backend pluggable)
- [x] **Phase 5**: LangGraph flow with `interrupt()` and tradeoff advisor
- [x] **Phase 6**: Streamlit app (roster grid, forecast chart, verification badge)
- [ ] **Phase 7**: Solver property tests, results table, demo GIF

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # add ",boost" to use LightGBM
python scripts/download_data.py    # real UCI Bike Sharing hourly data -> data/raw/hour.csv
python scripts/run_forecast.py     # backtest + next week's required headcount
pytest
```

## Forecaster (Phase 1)

- **Data**: [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), 17,379 real hourly rows (2011-2012). It stands in for customer traffic.
- **Model**: LightGBM if installed, else scikit-learn `HistGradientBoostingRegressor`.
- **Features**: hour, weekday, month, weekend flag, and same-hour demand 1-4 weeks ago. All lags are at least 168h, so a full week can be predicted directly with no leakage.
- **Evaluation**: expanding-window backtest over the last 8 weeks of the dataset (retrained before each week, predicting the whole next week) against a "same hour last week" baseline.

| Model | MAE (riders/hour) | RMSE |
|---|---|---|
| Seasonal-naive (same hour last week) | 72.47 | 119.88 |
| **Gradient boosting (ratio target + holidays)** | **56.82** (-21.6%) | **89.34** (-25.5%) |
| 75% model + 25% naive blend | 56.31 | 88.87 |

**What I learned along the way:** the first version predicted raw demand and scored *2.2% worse* than the naive baseline on a 4-week window. Two causes: tree models cannot extrapolate beyond training values, so 2012's growth over 2011 hurt them, and the test weeks included Christmas. Fixing it meant predicting a ratio to the recent weekly level, adding US holiday flags, and testing over 8 weeks instead of 4. The blend weight was picked on the same backtest, so treat the 0.7-point blend gain as optimistic; the model-only row is the honest headline.

**Holiday calendar:** US federal holidays by default, because the sample dataset is from Washington DC. Set `HOLIDAY_REGION=IN` (or pick "Indian public holidays" in the app) for Indian holidays, or point it at a CSV file with a `date` column for any other calendar. Match it to where your own demand data comes from: on the DC sample data, the US calendar is the right one.

- **Headcount**: `ceil(peak forecast hour in the shift / customers_per_staff_hour)`. The capacity ratio is a **manager-set policy**, not learned.

## Solver (Phase 2)

- **Typed rules** (`schema.py`): every rule is a validated Pydantic object (unavailability, max hours, minimum rest, required headcount, payroll cap, time-off preferences). Unknown staff or shifts are rejected, so a mis-parsed message fails loudly instead of producing a wrong roster.
- **CP-SAT model** (`solver.py`): one yes/no variable per (person, day, shift). Hard rules are constraints; soft goals (granted time-off, fair spread of shifts, low payroll) are in the objective.
- **Independent verification** (`verify.py`): plain Python that re-checks every hard rule on the returned roster. The "0 Rule Violations" badge comes from this checker, not from the solver, so an encoding bug cannot hide itself.
- **Conflict detection**: the roster is solved with every rule applied directly (fast). If that is `INFEASIBLE`, a deletion filter switches each rule off in turn and keeps it off when the rest is still impossible. What remains is a minimal set of rules that cannot all hold. Phase 3 turns that set into tradeoff options.
- **Scope**: a single role per shift; shifts must not cross midnight.

```bash
python scripts/demo_solve.py            # verified roster for next week's forecast
python scripts/demo_solve.py --break    # impossible rules -> INFEASIBLE + the conflicting rules
```

## Tradeoff advisor (Phase 3b)

When the rules clash, `advisor.py` turns the minimal conflict into up to three options. For each conflicting rule it tries the mildest change first (raise the payroll cap, raise an hour limit, shorten the rest gap, ask the cheapest staff to cover a shift they marked unavailable, or run a shift with fewer staff than the forecast), re-solves, and offers the change **only if the new roster passes the independent checker**. A shift's forecast and any manager requirement for it count as one headcount. The best option of each kind is kept and they are listed in this order: policy limits the manager owns, then people's time, then service level. No language model is involved, so no option can be invented.

## Message translator (Phase 4)

`translate.py` turns pasted staff messages into the typed rules the solver understands, with **no API key and no language model**: a rule-based parser recognises unavailability ("Ananya cannot work Wednesday evening", "I have an exam Tuesday evening"), soft preferences ("would prefer Sunday off"), weekly hour caps, minimum rest ("no evening to morning back-to-back"), required headcount and payroll caps ("keep payroll under Rs 45,000" or "45k").

Design rules:
- **Nothing is silently dropped.** Every message either becomes validated constraint objects or comes back with a reason ("shift 'night' is not defined", "no staff member recognised", "staff types such as part-timers are not defined").
- **Assumptions are surfaced.** If a message does not name people ("give 4 of 5 staff Saturday evening off"), the parser picks some and says so in a note for the manager to confirm.
- **The schema is the safety net.** Impossible values (need 0 staff, 30 hours of rest) are rejected by validation, not crashed on.
- **Pluggable.** Anything that returns the same `ParsedLine` objects (for example an LLM translator) can replace `RuleBasedTranslator`; the solver only ever sees validated objects.

```bash
python scripts/demo_translate.py
python scripts/demo_translate.py "Ananya cannot work Friday evening"
```

## Workflow (Phase 5)

`flow.py` holds the workflow as plain functions, and `graph.py` wires them into **LangGraph**:

```
messages -> translate -> solve --verified--> done
                           |
                      INFEASIBLE
                           v
                 advise -> choose (interrupt: the manager decides) -> apply -> solve again
```

- **Real human-in-the-loop**: the manager's decision is a LangGraph `interrupt()`. The graph pauses with its state saved by a checkpointer and continues when the answer arrives (`Scheduler.choose("A")`). Declining stops without changing any rule.
- **Bounded**: at most 4 rounds of conflict resolution, so the loop cannot run forever.
- **Testable without the framework**: the steps take their solver, advisor and "ask" function as arguments, so the workflow logic is tested with a fake solver, and the LangGraph wiring is tested separately.
- **Plain-data state**: everything in the graph state is JSON-friendly, so it can be checkpointed and shown in a UI.

```bash
python scripts/demo_graph.py              # impossible request -> options -> you choose -> verified roster
python scripts/demo_graph.py --choose A   # answer automatically
```

## Web app (Phase 6)

```bash
streamlit run streamlit_app.py
```

One page: the forecast chart, a policy panel (max hours, minimum rest, payroll cap), a box for staff messages and a **Forecast & Solve** button. The result is a coloured verification badge (`STATUS: OPTIMAL | 0 Rule Violations | Cost: Rs ...`) and the roster as a per-person grid, a per-shift calendar and a coverage check. If the rules clash, the page shows the conflicting rules and **Option A / B** buttons; choosing one re-solves and verifies before showing the roster. "Load an impossible example" reproduces the conflict on demand.

Display logic lives in `viewmodel.py` (plain pandas, unit tested); the page itself is thin.

## License

MIT
