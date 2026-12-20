; The derivative of a normalized policy vector sums to zero.
; Split into one action and the rest, decomposing arbitrary directional sums.
(set-logic QF_NRA)
(declare-const p Real)
(declare-const d Real)
(declare-const rest Real)
(declare-const r Real)
(declare-const other Real)
(declare-const baseline Real)
(declare-const eps Real)
(assert (and (> p 0) (< p 1) (= (+ d rest) 0) (<= 0 eps) (< eps 1)))
(check-sat)
(push)
; other = sum over remaining actions of directional derivative times reward
; derivative of negative expected reward equals a stopped baseline score loss
(assert (distinct (- (+ (* d r) other))
                  (- (+ (* d (- r baseline)) (- other (* rest baseline))))))
(check-sat)
(pop)
; Fixed exploration mixture scales the raw derivative. Uniform part is constant.
; For a two-action softmax with derivative p(1-p), expand the quotient rule.
(declare-const s Real)
(define-fun dp () Real (* p (- 1 p)))
(define-fun q () Real (+ (* (- 1 eps) p) (/ eps 2)))
(define-fun dq () Real (* (- 1 eps) dp))
(define-fun score () Real (- (* q (- r baseline) (/ dq q))
                             (* (- 1 q) (- s baseline) (/ dq (- 1 q)))))
(assert (or (<= q 0) (>= q 1) (distinct score (* (- r s) dq))))
(check-sat)
