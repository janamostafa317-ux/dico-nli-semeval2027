# Error Analysis — DiCo-NLI Track 1

## Evaluation Setup
Evaluation was conducted on the 660-example development set using three random seeds (42, 43, 44).

## Variant Comparison
| Variant | Mean Accuracy | Std |
|---|---:|---:|
| A | 0.8227 | 0.0145 |
| B | 0.8758 | 0.0076 |
| B2 | 0.8222 | 0.0192 |
| C | 0.8258 | 0.0061 |
| D | 0.8808 | 0.0072 |
| D2 | 0.8273 | 0.0045 |

## Detailed Error Analysis — Variant D
| Seed | Accuracy | Errors |
|---|---:|---:|
| 42 | 0.8864 | 75 |
| 43 | 0.8833 | 77 |
| 44 | 0.8727 | 84 |

The average accuracy across the three seeds was 0.8808. NEGATIVE_OTHER produced the largest number of errors in all three runs, followed by EQUIVALENCE. Forward and backward entailment were more consistently classified.

## Qualitative Findings
Some semantically similar expressions were incorrectly classified as EQUIVALENCE despite having directional entailment gold labels. This suggests difficulty distinguishing semantic similarity from bidirectional entailment.

## Limitations
The detailed confusion matrix and qualitative examples below refer to Variant D, Seed 42. Accuracy comparisons across all six variants use three seeds.


## Confusion Matrix - Variant D, Seed 42
Rows are gold labels and columns are predicted labels.

| Gold / Predicted | BACKWARD | EQUIVALENCE | FORWARD | NEGATIVE_OTHER |
|---|---:|---:|---:|---:|
| BACKWARD_ENTAILMENT | 177 | 10 | 3 | 0 |
| EQUIVALENCE | 11 | 152 | 11 | 0 |
| FORWARD_ENTAILMENT | 3 | 10 | 177 | 0 |
| NEGATIVE_OTHER | 8 | 12 | 7 | 79 |

## Errors by Gold Label - Variant D
| Gold Label | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 13 | 11 | 14 |
| EQUIVALENCE | 22 | 26 | 26 |
| FORWARD_ENTAILMENT | 13 | 11 | 14 |
| NEGATIVE_OTHER | 27 | 29 | 30 |

## Qualitative Error Examples
The following examples illustrate directional entailment pairs that were predicted as EQUIVALENCE:
- Pair dico_phrasis_0000024: "in destroying" versus "destroy".
- Pair dico_phrasis_0000087: "as national security adviser" versus "as his security adviser".
- Pair dico_phrasis_0000190: "The brownish and white dogs" versus "The tan and white dog".
- Pair dico_phrasis_0000198: "a chocolate bar" versus "a candy bar".

These examples suggest that the model sometimes treats related expressions as equivalent even when the annotated relation is directional.
