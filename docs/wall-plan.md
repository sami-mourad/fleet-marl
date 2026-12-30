# Static walls and yielding · CPU comparison plan

The question is whether consistent action handling improves clean yielding on new passing layouts under the original shaped QMIX objective. Train the silent retirement-aware GRU from initialization with seeds 16–21. Keep the original 2,400 shelf updates followed by 512 live mixed updates, exactly 256 bay episodes per model. Use the same case keys, exploration schedule in collected ticks, replay draws and parameter initialization. The trajectory and epsilon at a particular update can vary. No state from the evaluation boards enters training. Save the shelf endpoint as a secondary check. Score the fixed final models without checkpoint selection.

|Training|Greedy action and online Double-Q selection|Exploration|
|---|---|---|
|raw|All five actions|Uniform over five|
|wait|Convert a winning wall move to stay|Convert uniform wall draws to stay|
|mask|Best legal action including stay|Uniform over legal actions|
|bridge|Best legal action including stay|Convert uniform wall draws to stay|

Only static obstacles observed at the four neighboring cells are invalid. Peers remain unmasked. Store each executed command in replay and pass it back to the GRU. Train its centered utility. The target network evaluates the executed index selected by the online network at the next observation, including timeouts. Keep centering over five logits, the monotone mixer, retirement prior, potential shaping, discount, target lag, optimizer and loss fixed. The selection rule can change the numerical Bellman target. The wait arm gives no direct action credit to rejected proposals, which could leave those logits high. Record the proposals.

Cross each final actor with raw, wait and mask execution. The primary comparisons use each rule as trained, with mask execution for bridge. Compare raw training under each filter to distinguish an execution effect from learning. Compare mask to bridge for the exploration distribution, and bridge to wait for the greedy and bootstrap convention. Use the original pocket, the five previously inspected transfer assignments, crossing, ordinary shelf validation and a new geometry suite locked before scoring. The 64-case fingerprint is fdaa2dc2df2ffcdf430174c5228cc91daa6300fb6a5b9b10fc0a068b97504136. Keep the secondary test split closed.

Primary outcome on fresh layouts is all four arrivals, pair order reversed with one robot in the bay and zero blocked commands by either passing robot during the entire episode. Also count unassisted successes where neither proposed a static wall move, all-team block-free outcomes, early entry, native and enforced waits, interventions, blocked peer moves and eventual completions. Count exact paired gains and losses within each fit. Orientations are repeated cases and the six training seeds are the replicates. Report failures and costs to ordinary navigation. A few successes establish possibility only.
