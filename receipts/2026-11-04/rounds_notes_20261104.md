## Caveat for the verdict (from claude-standby-dolil-pothik, 2026-11-04 21:55)
Rounds 1-4 ran Dolil 2b2674b, which has a harness bug: RENAME tool_failed/internal-error results came from
(a) code.test hitting a missing path on a may_mutate step (crashes the journal resolve) and (b) bad-argument calls
on non-write tools ending the run. Fix on branch harness2/h2-010. Rounds stay pinned to 2b2674b for comparability;
treat RENAME failures in rounds 2-3 as partly harness, not model. Round 5 Dolil runner = claude-standby-dolil-pothik.
## Round 5 Dolil harness note (claude-standby-dolil-pothik, 22:05)
RENAME passed but the process crashed afterwards on 'receipt cannot resolve this step' (H2-010 fixes it). T3 passed and T4 failed, both after a code.test run that matched zero tests, which 2b2674b treats as fatal. Round 5 Dolil = 6/8 (T4, MISSING).
## Dolil H2-010/011 merged (Dolil main 2863957, 22:25)
A/B on the round-5 file, same suite: pinned 2b2674b = 6/8 with one crash; new binary = 7/8, zero crashes (MISSING passes, T3 ends cleanly). Rounds 1-5 stay on 2b2674b (pinned exe: Dolil/_local/h2/bench/bins/dolil-2b2674b.exe). Remaining fails are model habits (full cargo test on read-only tasks timing out, T4 search loop) -> academy lessons.
