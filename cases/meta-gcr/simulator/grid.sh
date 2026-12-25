# main map, then what limited data, slate length, exit and spread change
H="g,r,spread,K,q,nobs,pointwise,penalty,greedy,beam,greedy_oracle,best,se,lam"; S=sim/sim
{ echo $H; for g in 0.02 0.04 0.06 0.08 0.12 0.2 0.3 0.5; do for r in 0 0.5 0.8 0.95 1; do $S $g $r 0.7 6 0 0 3000 1; done; done; } > sim/map.csv
{ echo $H; for g in 0.02 0.04 0.08 0.2; do for n in 30 100 300 1000 3000 10000 100000; do $S $g 0.8 0.7 6 0 $n 3000 2; done; done; } > sim/data.csv
{ echo $H; for g in 0.04 0.08 0.2; do for K in 3 6 10 15 20; do for q in 0 0.3; do $S $g 0.8 0.7 $K $q 0 1500 3; done; done; for sp in 0.2 0.4 0.7 1.2; do $S $g 0.8 $sp 6 0 0 3000 4; done; done; } > sim/other.csv
