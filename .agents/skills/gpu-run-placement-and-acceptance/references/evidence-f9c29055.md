  if [ $rc -eq 0 ] && [ $ours -eq 0 ] && [ -z "$e0" ] && [ -z "$e1" ]; then line=$D/k1_submit_line_twocard.txt; fi

Slurm gives a one-card job `16:00.0` whenever both cards are free, and the card guard then requeues it. So such a job runs only while another job holds `16:00.0`. Launch it only then (owner, 2026-11-09).