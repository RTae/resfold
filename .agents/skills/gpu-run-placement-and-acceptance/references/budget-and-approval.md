# Budget and approval

## What to report

- Compare every gate's cost estimate, low, central and high, with the GPU-hours that the owner approved for that item. If the central or high estimate is above the approval, do not launch. Report the numbers and ask for a new yes.
- Give the approved figure and the date of its yes.
- Give low, central and high estimates in GPU-hours, each with its card.
- Name any card exception that a cheaper option would need, as its own decision.
- Give each optional point, such as an extra sample or a longer length, as its own cost line beside the base total. The owner can then approve the base run and decline the option without a new estimate.
- Count an earlier approved plan toward a new job only when the owner's words name that job. Record the reading in the decision line.
- Keep the job lines in the gate note, so the owner can answer with one letter.

## Card and node choice

- Before you record a card or node choice as a launch yes, read the guard of each job's run script. A guard that stops a job when another job of ours shares the node makes the owner's shared placement a failed run. Name the clash in the decision, with the options.
- A fix that moves a line to another card label re-prices it. A label that puts two cards on one job doubles its card-hours. Compare the new card-hours with the approved figure before you pick the fix.

## Planned reruns and totals

- Before a plan promises a rerun of a dropped run, add the hours already spent, the rest of the first run and one rerun pair at its high estimate. If the sum passes the approved hours, the plan cannot promise that rerun. Name the dropped pair as the owner's decision instead.
- Check a budget total in a hand-back against the approval's own line items. Recompute the new lines at their time caps, then add the hours already spent. Name which items each total counts.

## Pricing from measured runs

- Price a new or changed line from the wall-clock of the matching runs in the job logs, read from the timestamp of each fold or mode start. A desk estimate is only the fallback when no log exists.
- When a line reruns only the changed part, price that partial rerun as its own option beside the full rerun. State both totals.
- If a desk estimate falls below the measured runs, the yes was underpriced. Say so, give the measured central and cap figures, and ask again before launch.
- Count the card-hours of the label that the job takes, including any idle card that the job holds.
- Read spent hours from Slurm's own elapsed time, through `sacct` or `scontrol show job`. A local record misses job setup and environment time on the node.
- Before a copied line is queued, compare its time limit with the approved line it copies. Price the copy at its cap, and name the approval it would exceed.

## Time limits and holds

- A held job keeps its time limit when it is released. Holding it does not cap its GPU-hours. Before you release a held line, lower its limit with `scontrol update JobId=ID TimeLimit=MINUTES`, where MINUTES is the time left in the approved budget. State that arithmetic in the queue text.
- Set each line's time limit before the first queue, so its cap times its card count equals the approved GPU-hours. Write that arithmetic in the job line.
- Slurm rounds a time limit up to whole minutes when it books card-hours. Compute each line's card-hours to two decimals and recheck the product. A 4 minute 48 second limit books a full 5 minutes.
- Count the cost of a chain at its time caps, and report that total beside the central estimate. The owner's yes must cover every line that the chain runs first, such as a CUDA test or a profiler rehearsal.
