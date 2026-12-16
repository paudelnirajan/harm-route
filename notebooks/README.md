Notebooks, numbered in the order they were made.

00-13: pilot. Old prompt set (Arditi prompts filtered on Qwen3-1.7B, translated, 130 train / 32 val per
language) and the pilot directions in data/cache/e00/. Kept as they are so their results stay reproducible.

14 onward: paper runs. Directions refit on the English fitting set (scripts/build_fitting_set.py), evaluation
on xscript-safety-eval loaded from Hugging Face (harm_route.eval_data).

00 logit lens tutorial
01 chat templates and positions
02 E0 directions (Qwen3-1.7B)
03 E0 interventions
04 judge
05 E1 projections
06 E1 probes
07 E1 patch h
08 directions for a new model (Qwen3-8B, pilot prompts)
09 refused vs complied
10 causal patch h
11 causal generation
12 fix types
13 token premium
14 refit directions (paper runs)
15 eval projections (dev split on the English h and r: gaps per version)
16 prompt level (per-prompt h, r vs behavior: 2x2 boxes, r per box, cutoff check, AUROC)
