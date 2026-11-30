# Combined initial listening data for the state-feature experiment

This immutable concatenation preserves the original rows from final nightly
CSV 10 and the new focused CSV 2. It contains **324 measurements: 52 Pass,
18 Fail, 254 unknown**, with 70 known outcomes in 19 contexts across five
prompt families. This is a partial, targeted dataset, not a complete final test.

The source datasets remain unchanged. `snapshot_report.json` identifies their
SHA-256 values and both initial-testing protocol identifiers. The focused
snapshot explicitly retains human verdicts where automatic ASR screens
disagree; see its README. No final protocol approval is inferred or invented.

State features are collected separately through exact replay. They join on
comparison ID, reference audio, state, noise and hidden hashes. Training must
reject a missing or mismatched join. Labels are never copied to newly generated
adaptive trajectories, different seeds or other patches in a phrase.

The state experiment (`python -m experiments.patch_state`) audits the two
protocols separately before comparison. Existing final-training commands that
require a single approved protocol must wait for actual team review and an
approved unified export; do not rename protocols to bypass that check.

Both sources change one target patch following a fixed-32 prefix. Closed-loop
adaptive policies require separate rollout evaluation. Candidate budgets are
4/8/16/32; unmeasured budgets remain masked. Automatic quality diagnostics are
not additional training labels. Mac execution has not been performed.
