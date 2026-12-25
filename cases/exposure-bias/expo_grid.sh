# usage: bash expo_grid.sh ./expo outdir
S=$1; O=$2; H="g,rep,h,K,logger,L,mix,over_logged,over_own,over_last,gain,oracle,gain2,over2,se_gain,se_over"
{ echo $H; for P in 0 1 2; do for K in 3 6 10 20; do $S 0.2 0.3 0 $K $P 5000 0 30 1; done; done; } > $O/length.csv
{ echo $H; for P in 1 2; do for L in 1000 5000 20000 100000; do $S 0.2 0.3 0 6 $P $L 0 16 2; done; done; } > $O/logsize.csv
{ echo $H; for m in 0 0.01 0.03 0.1 0.3; do $S 0.2 0.3 0 6 2 20000 $m 30 3; done; } > $O/mix.csv
{ echo $H; for g in 0.05 0.1 0.2; do for h in 0 0.8; do for P in 1 2; do $S $g 0.3 $h 6 $P 20000 0 30 4; done; done; done; } > $O/strength.csv
