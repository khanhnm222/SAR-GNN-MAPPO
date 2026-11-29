**Table 1.** Mean VDR of the seven methods in the three scenarios with perfect communication and under link loss, channel cuts and reduced communication range

| Scenario | Method | perfect | p 0.25 | p 0.5 | p 0.75 | p 1 | belief cut | message cut | ρ 0.75 | ρ 0.5 | ρ 0.25 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Easy | GCN | 0.921 | 0.927 | 0.913 | 0.919 | 0.814* | 0.828* | 0.946 | 0.914 | 0.893 | 0.868 |
|  | GAT | 0.897 | 0.899 | 0.906 | 0.903 | 0.769* | 0.799* | 0.898 | 0.895 | 0.876 | 0.824* |
|  | DGAT | 0.870 | 0.888 | 0.880 | 0.880 | 0.742* | 0.758* | 0.873 | 0.884 | 0.875 | 0.827 |
|  | MLP | 0.874 | 0.881 | 0.863 | 0.860 | 0.774* | 0.774* | 0.874 | 0.875 | 0.838* | 0.831* |
|  | Greedy | 0.667 | 0.677 | 0.667 | 0.656 | 0.667 | 0.667 | 0.667 | 0.652 | 0.696 | 0.712 |
|  | Frontier | 0.996 | – | 0.998 | 0.998 | 0.931* | 0.942* | 0.997 | – | – | 0.999 |
|  | Bayes | 0.989 | – | 0.986 | 0.981 | 0.938* | 0.935* | 0.951* | – | – | 0.973* |
| Medium | GCN | 0.702 | 0.690 | 0.685 | 0.691 | 0.550* | 0.572* | 0.676 | 0.681 | 0.666* | 0.624* |
|  | GAT | 0.672 | 0.656 | 0.672 | 0.666 | 0.518* | 0.552* | 0.665 | 0.676 | 0.657 | 0.586* |
|  | DGAT | 0.638 | 0.639 | 0.647 | 0.623 | 0.496* | 0.540* | 0.645 | 0.637 | 0.607 | 0.587 |
|  | MLP | 0.659 | 0.661 | 0.686 | 0.634 | 0.544* | 0.544* | 0.659 | 0.663 | 0.663 | 0.609 |
|  | Greedy | 0.492 | 0.491 | 0.502 | 0.513 | 0.556* | 0.556* | 0.492 | 0.494 | 0.532 | 0.547 |
|  | Frontier | 0.844 | – | 0.878 | 0.847 | 0.558* | 0.619* | 0.802* | – | – | 0.766* |
|  | Bayes | 0.843 | – | 0.819* | 0.810* | 0.580* | 0.646* | 0.741* | – | – | 0.750* |
| Hard | GCN | 0.440 | 0.435 | 0.462 | 0.441 | 0.316* | 0.352* | 0.432 | 0.444 | 0.448 | 0.432 |
|  | GAT | 0.409 | 0.422 | 0.418 | 0.433 | 0.303* | 0.366 | 0.414 | 0.418 | 0.424 | 0.421 |
|  | DGAT | 0.337 | 0.344 | 0.328 | 0.331 | 0.328 | 0.325 | 0.326 | 0.343 | 0.336 | 0.348 |
|  | MLP | 0.362 | 0.373 | 0.379 | 0.380 | 0.355 | 0.355 | 0.362 | 0.374 | 0.362 | 0.368 |
|  | Greedy | 0.380 | 0.381 | 0.374 | 0.376 | 0.360 | 0.360 | 0.380 | 0.381 | 0.380 | 0.397 |
|  | Frontier | 0.370 | – | 0.403* | 0.375 | 0.215* | 0.284* | 0.320 | – | – | 0.346 |
|  | Bayes | 0.418 | – | 0.403 | 0.400 | 0.229* | 0.309* | 0.363* | – | – | 0.384* |

*Note:* columns $p$ are independent link loss on both channels; the two cut columns cut one channel only; columns $ρ$ give the communication range $ρ·r_comm$. GCN, GAT, DGAT, MLP denote MAPPO-GCN, MAPPO-GAT, MAPPO-DGAT, MAPPO-MLP. Frontier and Bayes were run on the conditions with values. * marks a difference from perfect communication (exact sign-flip test over seeds, Holm correction over the conditions of the row, $p_{Holm} < 0.05$).

**Table 2.** VDR (higher is better) under bursty loss, delayed map sharing and a map bandwidth limit, mean over 10 seeds

| Scenario | Method | perfect | i.i.d. | L = 10 | L = 50 | D = 5 | D = 25 | B = 100 | B = 25 |
|---|---|---|---|---|---|---|---|---|---|
| Easy | GCN | 0.921 | 0.919 | 0.917 | 0.886 | 0.919 | 0.879 | 0.936 | 0.892 |
|  | GAT | 0.897 | 0.903 | 0.893 | 0.881 | 0.896 | 0.837* | 0.913 | 0.879 |
|  | DGAT | 0.870 | 0.880 | 0.856 | 0.839 | 0.871 | 0.822* | 0.878 | 0.861 |
|  | MLP | 0.874 | 0.860 | 0.848 | 0.833 | 0.856 | 0.849* | 0.884 | 0.832 |
|  | Greedy | 0.667 | 0.656 | 0.679 | 0.706 | 0.690 | 0.666 | 0.667 | 0.662 |
|  | Frontier | 0.996 | 0.998 | 0.998 | 0.999 | 0.998 | 1.000 | 0.996 | 0.998 |
|  | Bayes | 0.989 | 0.981 | 0.980 | 0.975 | 0.991 | 0.971 | 0.991 | 0.986 |
| Medium | GCN | 0.702 | 0.691 | 0.701 | 0.668 | 0.679 | 0.589* | 0.674 | 0.672 |
|  | GAT | 0.672 | 0.666 | 0.660 | 0.637 | 0.657 | 0.580* | 0.649 | 0.632* |
|  | DGAT | 0.638 | 0.623 | 0.630 | 0.627 | 0.614 | 0.595 | 0.635 | 0.604 |
|  | MLP | 0.659 | 0.634 | 0.643 | 0.622 | 0.642 | 0.596 | 0.662 | 0.648 |
|  | Greedy | 0.492 | 0.513 | 0.498 | 0.538* | 0.525 | 0.502 | 0.493 | 0.491 |
|  | Frontier | 0.844 | 0.847 | 0.827 | 0.799* | 0.845 | 0.736* | 0.831 | 0.810* |
|  | Bayes | 0.843 | 0.810* | 0.814 | 0.776* | 0.820 | 0.734* | 0.829 | 0.837 |
| Hard | GCN | 0.440 | 0.441 | 0.457 | 0.417 | 0.407 | 0.377* | 0.451 | 0.412 |
|  | GAT | 0.409 | 0.433 | 0.411 | 0.424 | 0.404 | 0.395 | 0.409 | 0.411 |
|  | DGAT | 0.337 | 0.331 | 0.321 | 0.339 | 0.338 | 0.332 | 0.342 | 0.346 |
|  | MLP | 0.362 | 0.380 | 0.392 | 0.370 | 0.358 | 0.357 | 0.374 | 0.359 |
|  | Greedy | 0.380 | 0.376 | 0.375 | 0.378 | 0.391 | 0.356 | 0.370 | 0.376 |
|  | Frontier | 0.370 | 0.375 | 0.399 | 0.387 | 0.367 | 0.321 | 0.382 | 0.392 |
|  | Bayes | 0.418 | 0.400 | 0.395 | 0.378* | 0.420 | 0.354* | 0.399 | 0.389* |

*Note:* i.i.d. is independent loss at $p = 0.75$ (Table 1); $L$ is the mean burst length of the Gilbert–Elliott channel at the same 75% loss; $D$ is the delay of map sharing (steps); $B$ is the number of map cells each UAV can receive per step. * marks a difference from perfect communication (exact sign-flip test, Holm correction over the six new conditions of the row, $p_{Holm} < 0.05$).

**Table 3.** Difference in VDR between MAPPO-GCN and MAPPO-MLP, paired by seed, under each evaluation condition

| Condition | Easy | Medium | Hard |
|---|---|---|---|
| perfect | +4.7 [+2.6, +6.5] (9)* | +4.3 [+1.8, +7.3] (8) | +7.8 [+5.6, +9.8] (10)* |
| p = 0.25 | +4.7 [+2.8, +6.3] (9)* | +3.0 [−0.1, +6.0] (8) | +6.2 [+3.1, +8.4] (9) |
| p = 0.5 | +4.9 [+2.5, +7.2] (9)* | −0.1 [−3.4, +3.3] (4) | +8.3 [+3.9, +12.7] (9) |
| p = 0.75 | +5.9 [+3.5, +8.3] (9)* | +5.7 [+3.8, +7.5] (9)* | +6.2 [+2.5, +10.3] (8) |
| p = 1 | +4.0 [+0.2, +7.3] (9) | +0.6 [−3.0, +3.8] (5) | −3.9 [−8.1, +0.5] (2) |
| belief cut | +5.4 [+1.3, +9.5] (8) | +2.8 [+0.0, +5.1] (8) | −0.3 [−5.7, +5.7] (4) |
| message cut | +7.2 [+4.2, +9.8] (9)* | +1.7 [−1.8, +5.3] (5) | +7.0 [+3.2, +10.9] (9) |
| ρ = 0.75 | +3.9 [+1.8, +5.8] (8)* | +1.8 [−2.2, +5.8] (5) | +7.0 [+3.8, +10.1] (9)* |
| ρ = 0.5 | +5.5 [+3.5, +7.7] (10)* | +0.2 [−2.7, +3.5] (4) | +8.5 [+5.4, +11.6] (10)* |
| ρ = 0.25 | +3.7 [+0.3, +7.1] (7) | +1.5 [−2.3, +4.7] (8) | +6.4 [+2.1, +10.1] (8) |

*Note:* mean [95% bootstrap CI] in percentage points (number of seeds out of 10 in which the GCN wins). * marks $p_{Holm} < 0.05$ (sign-flip permutation test, Holm correction over the ten conditions of the scenario).

**Table 4.** VDR of the methods on Hard with energy depletion and with the energy limit removed

| Method | perfect, normal | perfect, no depletion | p = 0.75 | p = 1 | belief cut | ρ = 0.25 |
|---|---|---|---|---|---|---|
| GCN | 0.440 | 0.558 | +3.1* (+0.1) | −6.1 (−12.4) | −4.2 (−8.8) | −0.4 (−0.8) |
| GAT | 0.409 | 0.561 | −2.1 (+2.4) | −13.6* (−10.6) | −4.0 (−4.3) | −3.3 (+1.2) |
| DGAT | 0.337 | 0.420 | +1.1 (−0.6) | −1.3 (−0.8) | +1.6 (−1.2) | −0.5 (+1.1) |
| MLP | 0.362 | 0.501 | +2.1 (+1.8) | +1.6 (−0.7) | +1.6 (−0.7) | +1.2 (+0.6) |
| Greedy | 0.380 | 0.402 | −0.7 (−0.4) | +3.6 (−2.0) | +3.6 (−2.0) | +1.1 (+1.7) |

*Note:* no depletion means that a UAV whose energy is exhausted keeps flying. Changes are in percentage points relative to the perfect-communication cell of the same energy mode; the value in brackets is the change with depletion. * marks $p_{Holm} < 0.05$ (sign-flip permutation test, Holm correction over the four conditions of the row).
