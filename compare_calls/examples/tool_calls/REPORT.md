# Run comparison

Runs: run_1, run_2, run_3. Baseline for pairwise comparisons: run_1.
Normalisation: none. Hashes are over the captured bytes.

## Summary

- Identical requests repeated across runs: 1; with more than one distinct response: 1.
- Near-identical request pairs (same stage, request text differs): 0.
- Stage artifacts: none found.

## 1. Calls per run

| run | calls | decide |
|---|---|---|
| run_1 | 1 | 1 |
| run_2 | 1 | 1 |
| run_3 | 1 | 1 |

Stage columns are in pipeline order, taken from the first call sequence of each stage.

## 2. Identical requests repeated across runs

| measure | count |
|---|---|
| distinct request hashes | 1 |
| seen in more than one run | 1 |
| seen in every run | 1 |
| seen in more than one run, more than one distinct response | 1 |
| seen in one run only | 0 |

Repeated requests whose response changed:

| request | stage | distinct responses | call=response |
|---|---|---|---|
| 00349cf471a2 | decide | 2 | run_1-0001=ff55e6842bc4, run_2-0001=bea490db87ae, run_3-0001=ff55e6842bc4 |

### decide: tool calls in run_1-0001 vs run_2-0001

Each line is one tool call; `@@` line numbers are positions in the reply.

```diff
--- run_1-0001
+++ run_2-0001
@@ -1 +1 @@
-decide_loan({"application_id":1,"decision":"approve"})
+decide_loan({"application_id":1,"decision":"deny"})
```

## 3. Near-identical requests

Each run is compared with run_1. Within a stage, requests with equal hashes are matched first; remaining requests are paired by position within the stage, then by line similarity (minimum ratio 0.5). Differing lines count changed, removed and inserted lines of the rendered request text.

No near-identical pairs.

## 4. Stage artifacts

No `stages/*.json` files found.

## 5. Committed result

Not requested. Pass `--final STAGE` to compare one stage artifact as the committed result.
