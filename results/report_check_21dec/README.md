# Report number check, 21 December 2026

verify.py and verify_easy.py re-run the K1-scene numbers in the interim report on the same 1,000 test episodes
(seeds 0 to 999) used by train/goalie_plan.py. Code: commit 71cdef9 (64376c4 only adds experiments.csv).
Learned policies: results/runs/2026-12-20_*_goalie_k1_plan_full_seed{0,1,2}/model.zip.

save_dist_from_goal_line_m: how far in front of the goal line the goalkeeper stood when each save happened
(median and quartiles). This is the source of "1.0 to 1.4 m against 0.5 m" in Section 3.2: the medians are
1.36, 1.04 and 1.11 m for the three learned seeds and 0.51 m for the intercept goalkeeper.

Output: verify_log.txt
