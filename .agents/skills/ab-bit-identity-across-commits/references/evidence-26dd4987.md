1. :40-44  Two arrays with the same bytes count as "identical", NaN or inf included. A NaN at the same place on both sides of a pair therefore passes the bit check, and streamfold run's bits rule reads it as equal.
2. :46-47  both_nan counts a NaN on both sides as an equal value in `differing`.
3. :49     d[both_nan] = 0.0 sets that place's difference to zero.
4. :51     np.nanmax(d) skips a NaN in d. A NaN on one side only gives d = NaN there, so the largest difference ignores it.
a. Count the values that are not finite on each side of every float array.
b. A row with a value that is not finite on either side gets the status "nonfinite", never "identical", even when the bytes match.
c. The largest difference becomes inf when a NaN or inf sits on one side only.