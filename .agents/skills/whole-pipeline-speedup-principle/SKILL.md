---
name: whole-pipeline-speedup-principle
description: Use when scoping a speedup across trunk and diffusion.
---
# Speedup ideas cover the whole pipeline

Directive: state one principle for a speedup, then apply it to every phase of the model, the trunk and the diffusion module. Do not scope the idea to the one module that was measured first.

- Write the principle in one plain sentence, such as "move a tensor only when a later operation reads it". The same sentence must hold for every phase.
- Each phase may use its own method when its mechanics differ. Keep the principle the same.
- Before you claim a gain for a phase, measure that phase's exposed time, as CLAUDE.md requires: localize the peak and the time share first.
- Report the whole-model result last, with every phase in it.
- When a phase gets no gain, say so in one clause in the same note.