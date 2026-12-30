import SquaredKernel

/-! Run `lake env lean Audit.lean`. Every result should depend only on
`propext`, `Classical.choice` and `Quot.sound`, the standard axioms of Lean. -/

open SquaredKernel

#print axioms lemma1
#print axioms gammaSq_eq
#print axioms gammaSq_exp
#print axioms lemma2
#print axioms theorem1a
#print axioms theorem1b
#print axioms theorem1c
#print axioms theorem1d
#print axioms theorem2a
#print axioms lowerBound_phi
#print axioms lowerBound_near
#print axioms theorem2b
#print axioms corollary_probability
#print axioms corollary_linear
#print axioms theorem3_known
#print axioms theorem3_estimated
#print axioms Cknown_exp
#print axioms Cest_exp
#print axioms Cknown_one
#print axioms Cest_one
#print axioms phase_helps
#print axioms quarter_lt_Cest
#print axioms theorem4_fitted
#print axioms theorem4_squared
#print axioms beats_fitted
#print axioms beats_linear_along
#print axioms skew_bias
#print axioms kurt_bias
#print axioms beats_fitted_skew
#print axioms beats_fitted_kurt
