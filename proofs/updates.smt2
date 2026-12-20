; Each query asserts the negation of one algebraic equality. UNSAT proves it
; for arbitrary real inputs satisfying the indicated hypotheses.
(set-logic QF_NRA)
(declare-const e Real) ; exp(logit j)
(declare-const s Real) ; sum exp(other logits)
(declare-const r Real) ; reward of j
(declare-const u Real) ; sum exp(i)*reward(i) for other actions
(declare-const b Real) ; score-independent baseline
(declare-const y Real) ; one-hot component for j
(define-fun Z () Real (+ e s))
(define-fun N () Real (+ (* e r) u))
(define-fun p () Real (/ e Z))
(define-fun V () Real (/ N Z))
(assert (> e 0))
(assert (>= s 0))
; Derivative of -(e*r+u)/(e+s), using d e/d logit_j = e.
(push)
(assert (distinct (/ (- (* e N) (* e r Z)) (* Z Z)) (* p (- V r))))
(check-sat)
(pop)
; Centering all rewards subtracts exactly b from expected return.
(push)
(assert (distinct (/ (+ (* e (- r b)) (- u (* s b))) Z) (- V b)))
(check-sat)
(pop)
; Centered policy gradient equals raw policy gradient.
(push)
(assert (distinct (* p (- (- V b) (- r b))) (* p (- V r))))
(check-sat)
(pop)
; CE derivative after splitting out the target weight y.
(push)
(assert (distinct (+ (* y (- p 1)) (* (- 1 y) p)) (- p y)))
(check-sat)
(pop)
; Residual linear layer for one input feature, one rank and one output.
(declare-const x Real)
(declare-const w Real)
(declare-const a Real)
(declare-const d Real)
(declare-const g Real)
(push)
(assert (distinct (* x (+ w (* a d))) (+ (* x w) (* (* x a) d))))
(check-sat)
(pop)
; LoRA reverse-mode adjoint identity, for arbitrary differential directions.
(declare-const da Real)
(declare-const dd Real)
(push)
(assert (distinct (* g x (+ (* da d) (* a dd))) (+ (* da x g d) (* dd x a g))))
(check-sat)
(pop)
; Adam rewrite. h denotes the common nonnegative square root.
(declare-const lr Real)
(declare-const m Real)
(declare-const h Real)
(declare-const c Real)
(assert (> c 0))
(assert (>= h 0))
(push)
(assert (distinct (/ (* lr (/ m c)) (+ h 0.000001)) (/ (* (/ lr c) m) (+ h 0.000001))))
(check-sat)
(pop)
; Two-action advantage relative to uniform, including a negative outcome gap.
(push)
(assert (distinct (- (+ (* p r) (* (- 1 p) b)) (/ (+ r b) 2)) (* (- p 0.5) (- r b))))
(check-sat)
(pop)
; For sampled action j, sum over possible sampled actions of
; probability * advantage * (p_j - indicator(action == j)).
; u is the weighted sum for other actions, with a common baseline b.
(push)
(assert (distinct (+ (* p (- r b) (- p 1)) (* p (/ (- u (* s b)) Z))) (* p (- V r))))
(check-sat)
(pop)
; Softcap differential via the exponential quotient for tanh.
; e = exp(2*raw/c), de/draw = 2e/c, c > 0.
(push)
(define-fun t () Real (/ (- e 1) (+ e 1)))
(assert (distinct (* c (/ (* 2 e) c) (/ 2 (* (+ e 1) (+ e 1)))) (- 1 (* t t))))
(check-sat)
(pop)
; A selected block has weight e, scalar value x, scalar key a.
; Other weights sum to s and weighted scalar values sum to u.
; Chain rule through its gate in direction da (d logit = a * da).
(push)
(define-fun mix () Real (/ (+ (* e x) u) Z))
(assert (distinct
  (* a da (/ (- (* e x Z) (* e (+ (* e x) u))) (* Z Z)))
  (* da a p (- x mix))))
(check-sat)
(pop)
; One four-way score menu. The policy cannot beat its menu maximum.
(push)
(declare-const p1 Real)
(declare-const p2 Real)
(declare-const p3 Real)
(declare-const p4 Real)
(declare-const r1 Real)
(declare-const r2 Real)
(declare-const r3 Real)
(declare-const r4 Real)
(declare-const top Real)
(assert (and (>= p1 0) (>= p2 0) (>= p3 0) (>= p4 0) (= (+ p1 p2 p3 p4) 1)))
(assert (and (<= r1 top) (<= r2 top) (<= r3 top) (<= r4 top)))
(assert (> (+ (* p1 r1) (* p2 r2) (* p3 r3) (* p4 r4)) top))
(check-sat)
(pop)
