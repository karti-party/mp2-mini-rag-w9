# MP2 - Chunking experiments (reference table)

Four chunking setups were run against the same two predefined questions (q1, q2). Setups C and D were also run on the three learner questions (q3-q5), which were written after A and B had been run. Scores are "Facts matched" from `python mp2_rag.py validate` (an exact-phrase check on the answer, so it is a diagnostic, not a grade).

## Setups

| Run | Chunking | Section title embedded? | Chunks |
|---|---|---|---|
| A | Sentence packing, 175 chars, 25-char overlap | yes | 232 |
| B (baseline) | Paragraph packing (sections split at headings), 350 chars | yes | 75 |
| C (submitted) | Paragraph packing (sections split at headings), 600 chars | no | 68 |
| D | Paragraph packing (sections split at headings), 600 chars | yes | 68 |

## Facts matched

| Run | q1 (/5) | q2 (/6) | q3 (/3) | q4 (/1) | q5 (/5) | Source-match |
|---|---|---|---|---|---|---|
| A | 1 | 0 | not run | not run | not run | 2/2 |
| B | 1 | 2 | not run | not run | not run | 2/2 |
| C, first run | 2 | 4 | not run | not run | not run | 2/2 |
| C, final run (saved as `mp2_validation.txt`) | 2 | 5 | 3 | 1 | 4 | 5/5 (total 15/22) |
| D | 0 | 4 | 3 | 1 | 3 | 5/5 (total 11/22) |

Note: after checking the actual retrieval, I found that on D the 0/5 for q1 is inaccurate: the correct chunk (The Identity of the Assistant) was retrieved and the model misread it (see Notes below). Read as 1/5, D totals 12/22.

## Sections retrieved (from `ask` sessions)

| Run | Question | Sections of the 3 retrieved chunks |
|---|---|---|
| A | q2 | The Death of Julia Stoner (all three) |
| B | q2 | The Death of Julia Stoner (two), The Explanation |
| C | q2 | Helen's Predicament, The Death of Julia Stoner, The Explanation |
| C | q1 | Opening, Holmes Investigates, The Strange Work |
| D | q1 | Holmes Investigates, Opening, The Identity of the Assistant |

## Notes

- Source-match only checks that the cited story file is the expected one. It passed in every run.
- Identical code gave q2 = 4/6 on one run and 5/6 on another (run C), so a one-fact difference between runs can be noise.
- In run D, q1's answer was a misread of the correct chunk (it said the assistant was "part of a scheme involving Clay"). The recorded score is 0/5; read as 1/5 it would make run D 12/22.
- Raw validate output is saved for the baseline (`mp2_validation_baseline.txt`) and for run C (`mp2_validation.txt`).
