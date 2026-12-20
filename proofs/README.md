# What the fast path preserves

This is an algebraic equivalence proof for the finite-choice output head in exact arithmetic. The Rust implementation uses rounded floating point. The independent tests check its numerical error. No claim here proves generalization or bounds every floating-point execution.

## 1. Projection and masking commute

Let X be a fixed batch of n hidden vectors, W the frozen vocabulary-by-hidden output matrix, A and B the two trainable low-rank factors, and S the ordered column selector for k distinct legal tokens. The reference computes all logits, gathers legal logits and takes a softmax only over the legal choices. The activation is f(z) = C tanh(z/C), C > 0.

By linearity, associativity and the fact that f acts on each entry separately,

    f(X(Wᵀ + AB)) S = f(X(Wᵀ S) + (XA)(BS)).

Each output column on the right is therefore exactly its corresponding selected column on the left. Subtracting a row maximum prior to exponentiation cancels in the numerator and denominator. The legal distributions are identical. X and W are frozen so their projected product can be reused across all steps with the same inputs. This argument does not apply to changing representations or to a softmax whose denominator includes illegal choices.

## 2. Gradients

Write p for the legal softmax of one row of capped logits z. Differentiating exp(zᵢ) divided by the sum of exponentials gives ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ). For one-hot label y, the derivative of −Σ yᵢ log pᵢ is pⱼ − yⱼ because Σ yᵢ = 1.

For fixed returns r and an action-independent constant b, the negative expected centered return is −Σ pᵢ(rᵢ − b) = −V + b, with V = Σ pᵢ rᵢ. Its derivative is pⱼ(V − rⱼ). Subtracting each row's mean return changes the loss by a constant, preserving its gradient. The same result holds for other baselines independent of the model parameters.

Let G denote either derivative multiplied entrywise by (1 − tanh²(raw/C)) / n. This is the derivative of the batch mean with respect to the uncapped score by the chain rule. Put D = BS. The scalar differential is the sum over all entries of G multiplied by X(dA)D + XA(dD). Regrouping finite sums gives

    ∇A = Xᵀ(GDᵀ)             ∇D = (XA)ᵀG.

The unselected output columns have zero gradient. All matrix identities reduce to the scalar multiply/add and reverse-mode identities checked by Z3, summed over the free indices.

## 3. Update equivalence by induction

Assume the same initial A, selected B columns, first and second moments, step number, frozen features, labels, order, and hyperparameters. The projection argument gives equal probabilities and the gradient argument gives equal gradients for all shared parameters at step zero. Adam updates each parameter and its moments coordinatewise. Equal gradients and state yield equal next state, including bias correction and positive epsilon. This reestablishes the induction hypothesis for the next step. Thus every finite sequence of these updates agrees in exact arithmetic. Global clipping, shared normalization over other columns, changing menus with discarded optimizer state, and different batch schedules require their own argument.

## 4. Two-action board objective

For two observed returns r and b, let p = sigmoid(s) be the probability of the first choice. Relative to a uniform policy the expected improvement is

    pr + (1−p)b − (r+b)/2 = (p−1/2)(r−b).

This explains the reward term in Board.objective. For d the action difference and u the vector of output changes times 0.48, s = u·d. For a row of width h with weight w, the derivative of the regularized row loss with respect to u is

    [−w(r−b)p(1−p) + 0.15s]d + 0.07u/h.

This objective evaluates a relative preference shift under two logged continuations. It is not a guarantee that any particular action or policy will win. It cannot establish the correctness of the simulator or the distribution of future games.

## Scope of the machine checks

Run `z3 proofs/updates.smt2`. Each of twelve queries asks for a counterexample to an algebraic claim. All returned `unsat` with Z3 4.15.1. The script takes derivative rules, positive exponential values and the common square-root term as premises. The calculus, matrix summations and induction are justified above. No solver translated or verified the executable, memory safety, model encoder, or hardware arithmetic.

Run `python examples/verify.py` for an independent float64 implementation using explicit softmax Jacobians, full low-rank products and centered directional differences. It compares forward probabilities, losses and optimizer moments to the compiled Rust code. The first Adam moment starts at zero so its value divided by 0.1 exposes the gradient. The test randomizes both factors so it exercises gradients for both matrices on the first step.

## 5. Sampled returns and softcapping

For a sampled action i with fixed advantage aᵢ, the derivative of the implemented weighted negative log probability is aᵢ(pⱼ − δᵢⱼ). For an on-policy draw whose conditional mean advantage given i is rᵢ − b, the expectation over i is

    Σᵢ pᵢ(rᵢ − b)(pⱼ − δᵢⱼ) = pⱼ(V − rⱼ).

This requires the policy that sampled the action, a common action-independent baseline and no gradient through the advantages. A single sample need not equal the full-menu gradient. With e = exp(2 raw/C), tanh(raw/C) = (e−1)/(e+1). Differentiating the quotient and multiplying by C gives 4e/(e+1)² = 1−tanh²(raw/C). Queries 9 and 10 check these algebraic simplifications.

## 6. Reuse, state layout and chunk boundaries

Assume a single owner, immutable weights, tokenizer and encoder, valid finite inputs, and no direct edits to private storage. The private text cache is keyed by the ordered tuple of immutable prompts and the encoder and tokenizer. The public text feature accessor returns a copy. The training cache additionally checks trainer identity, objective, target dtype and contents, and feature equality or identity of the private snapshot. Consequently a hit reuses exactly the same X, frozen projection and targets. The returned loss and gradients still depend on the current parameters. REINFORCE never uses the job cache.

For h features, k choices and rank r, let L = (h+k)r. For each of parameters, first moments and second moments in order, the packed row of length L contains A at offset ir+j and B at offset hr+jk+q for feature i, rank j and choice q. The ranges are disjoint and cover the row. Reshaping the two contiguous slices in row-major order inverts packing, with no dtype conversion. There is a single current state in either packed or MLX form. The native update writes a private copy and commits only after success. Reading the MLX arrays materializes this state before prediction, checkpointing or a backend change.

Let T advance state including the Adam step index once. A chunk of m updates computes Tᵐ. Since Tᵐ followed by Tⁿ is Tᵐ⁺ⁿ, splitting at 128 preserves the trajectory. The extra forward pass reads the final parameters and exits before applying any optimizer change. A failure in a later chunk leaves earlier successful chunks committed. Tests compare 257 individual calls, chunked training and checkpoint continuation. These statements rely on valid buffers and correct floating-point operations. The machine checks do not prove these implementation premises.

## 7. Binary fit and fresh inputs

For binary labels define y = +1 for the first choice and −1 for the second. Let λ be the positive ridge option times the mean squared row norm of nonzero feature matrix X. The Hessian of

    (||Xv − y||² + λ||v||²)/2

is XᵀX + λI, positive definite because its quadratic form at nonzero d is ||Xd||² + λ||d||² > 0. The unique minimizer solves (XᵀX + λI)v = Xᵀy. For fewer rows than columns use v = Xᵀ(XXᵀ + λI)⁻¹y. Substitution verifies the same normal equation by associativity. The tests compare both branches with an independently augmented least-squares system.

For original output rows w₀ and w₁ set the first column of A to v − (w₀ − w₁) and the first row of B to (1/2, −1/2), zero elsewhere. The resulting difference of output rows is exactly v. A positive softcap is strictly increasing, so the sign determines the selected class in exact arithmetic. Numerical ties are possible. This solves regularized least squares on raw margins. It makes no calibration or classification guarantee on unseen examples.

A shared frozen forward pass is valid for disjoint prompts when each layer's batch row depends only on that row. Embedding lookup is row-local. The attention, convolution and expert operations of the inference model preserve that property, and the loop stores one message history per row. By induction every final feature depends only on its input row and frozen parameters. The training call slices off query rows before processing labels, gradients or optimizer state. Batched hardware kernels can round differently. This argument assumes the runtime implements row independence and does not establish bitwise reproducibility.

A counterexample to guaranteed predictive accuracy is two equally likely examples with the same observed input and opposite labels. Every deterministic predictor is correct on exactly half of them. No stronger proof of the optimizer changes this information limit.

## 8. Transformer adapters and policy objectives

The resident training client targets full causal attention with no dropout, fixed tokenization and frozen embeddings. Suppose trainable parameters θ occur only in the final L blocks. Write the network as Hθ(F(X)) with F independent of θ. Holding the evaluated F(X) fixed during backpropagation is exact because ∂F/∂θ = 0. A right-padded position cannot affect an earlier, unpadded position under causal attention. Each example has its own batch row. The completion beginning after p prompt tokens is predicted at zero-based positions p−1 through p+k−2 for k answer tokens. Final normalization and projection are position-wise. Gathering these positions before projection preserves the distribution at every scored token, including the full vocabulary denominator. The finite-choice mode changes that denominator by design.

For completion i let ℓᵢ be its target token log probability, wᵢ its nonnegative weight. Each microbatch accumulates the gradient of −Σ wᵢℓᵢ and mass Σ wᵢ. One division by total mass gives exactly the concatenated weighted mean gradient. For signed advantages use token count as the mass and keep each advantage fixed. Clip the combined gradient by multiplying by min(1, limit / norm) before updating both Adam moments. Clipping separately or averaging per-batch means would generally give a different update. Custom objectives must return sums with a consistent user-supplied normalization mass.

For a fixed old log probability bᵢ, rᵢ = exp(ℓᵢ − bᵢ) has derivative rᵢ with respect to ℓᵢ. The importance-weighted loss is −rᵢAᵢ. The clipped PPO surrogate negates the smaller of rᵢAᵢ and clip(rᵢ,0.8,1.2)Aᵢ. Its derivative vanishes above 1.2 for positive advantages and below 0.8 for negative advantages. Away from those regions and the two kinks it is −rᵢAᵢ. At the sampling policy rᵢ=1, giving the same gradient as REINFORCE. These are token-wise surrogates. They do not prove an increase in future return. Under sampling distributions with zero support, invalid behavior probabilities, or rewards differentiated through the policy, the usual importance-sampling interpretation need not hold.

The first ten Z3 checks predate this transformer client. Its tests use independent dense forward and gradient calculations on tiny tied and untied networks, analytical clipping derivatives, state and export round trips and a measured quantized checkpoint comparison. They do not verify all hardware kernels, tokenizers, hosted APIs, or model families.

## Residual attention and branch scores

For fixed normalized residual blocks kᵢ, the trainable final attention computes α = softmax(Kq/√d) and m = Σ αᵢkᵢ. The derivative of m with respect to logit i is αᵢ(kᵢ − m). The penultimate solver query checks one component of this quotient rule in an arbitrary direction. Summation over logits gives the query gradient. The captured blocks are reusable because neither q nor the final normalization gain enters any earlier computation. Updating any earlier layer would invalidate that argument. The numerical tests check the smooth, unrounded path and compare the fused update to MLX. Training through BF16 casts uses the MLX gradient convention.

For fixed measured returns r and any probability distribution π over the four evaluated actions, the expected score Σ πᵢrᵢ cannot exceed max rᵢ. The final query checks this upper bound. Equality requires zero mass on every strictly inferior action. Maximizing this objective on training states cannot constrain all predictions on new maps. Hidden board context, incomplete menus, statistical error and quantization are outside this guarantee. The reported best-action metric counts a greedy tie as correct if the action chosen attains the measured maximum.

## Shared menu scorer

Let X contain one action per row, with binary word indicators, and let C = I − 11ᵀ/k for a menu with k choices. MenuRanker minimizes Σ ‖C(Xw − r)‖² + λ‖w‖². Since C is symmetric and idempotent, the normal matrix is Σ XᵀCX + λI. For every nonzero direction z its quadratic form is Σ ‖CXz‖² + λ‖z‖² > 0 when λ > 0. This gives a unique real solution. C annihilates any constant per-menu offset, so the map's starting score cancels. Permuting each menu and its rewards together preserves the loss. The implementation uses a dense normal-equation solve and tests it against stacked least squares. Floating-point conditioning still matters for tiny λ.

## Paired menu updates

For one prompt let q be the deployed mixture of softmax probabilities
and a fixed uniform exploration distribution. The distribution is normalized.
For any parameter direction, write dᵢ for the directional derivative of
qᵢ. Then Σ dᵢ = 0. With measured rewards r held fixed, the directional
derivative of negative expected reward is

    −Σ dᵢ rᵢ = −Σ dᵢ (rᵢ − b).

The score-function form uses fixed weights qᵢ(rᵢ − b) multiplying the
negative derivative of log qᵢ. The same expression follows for positive
probabilities. A fixed exploration rate ε scales softmax derivatives by
1−ε. Temperature is already part of the logits. The implementation directly
differentiates the centered return, avoiding division by small probabilities.

Repeated occurrences of a prompt have identical distributions within a
snapshot. Summation over visits and actions commutes, so centered rewards
can be accumulated per prompt and divided by the number of decisions.
Dividing by the number of actions as well would change gradient scale.
This identity assumes a fixed action order, finite complete reward vectors
and a fixed continuation during each measurement. Multiple correlated
rollouts affect the weighting and cannot create independent evidence.

Run `z3 proofs/paired.smt2`. The expected outputs are sat for the shared
premises, unsat for the negated centering identity and unsat for the
negated two-action exploration identity. The menu test compares three
successive updates to explicit weighted log-probability gradients.
