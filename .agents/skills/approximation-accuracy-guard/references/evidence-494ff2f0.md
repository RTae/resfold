FP8 does not have more precision than INT8 here; it has more range. Precision is how finely a format tells close values apart, and range is how far it reaches from small to large.

- **FP8 (E4M3)** spends 4 of its 8 bits on the exponent (range), leaving 3 bits of detail after the leading digit. BF16 keeps 7. So each FP8 value carries about 2⁽⁷⁻³⁾ = 16 times BF16's rounding error. The measured bias error was 8.9 to 16.1 times BF16's, which is that 16 showing up.
- **INT8 with a scale per small group** spreads all its steps evenly from zero to the group's largest value. That gives about 7 bits of detail for the large values, the same as BF16. The measured error was 0.77 to 1.00 times BF16's.

**NVFP4** keeps only 1 bit of detail, with a shared scale per block of 16 values. By the same count, its error is about 2⁽⁷⁻¹⁾ = 64 times BF16's. So for the attention bias it should do worse than FP8, not better. This is arithmetic from the bit counts; we have not measured NVFP4 on AF3's attention.

NVFP4 works in the large matrix products of linear layers. There, thousands of independent rounding errors average out inside each long sum. Our earlier NVFP4 result came from such layers in Boltz-2, and its control could no longer be checked. The attention bias gets no such averaging, because each value lands in one score.