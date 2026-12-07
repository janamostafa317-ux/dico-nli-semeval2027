"""Label set and the label of the *reversed* direction.

The order below is alphabetical, i.e. the same order as sklearn's LabelEncoder
used by the official starter kit.
"""
LABELS = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
L2I = {label: i for i, label in enumerate(LABELS)}
BWD, EQV, FWD, NEG = 0, 1, 2, 3

# INV[a] = label of the reversed pair when the original pair has label a.
# FORWARD <-> BACKWARD, EQUIVALENCE -> EQUIVALENCE, NEGATIVE_OTHER -> NEGATIVE_OTHER.
INV = [FWD, EQV, BWD, NEG]
