# Pareto Optimization Function in CWIN-UNET Search

Based on the analysis of the `hct_net/train.py` and `utils/pareto_optimization.py` codebase, the neural architecture search uses a **Multi-Objective Pareto Optimization** approach with 3 main objectives (f1, f2, f3). The ultimate goal is to minimize all three objectives simultaneously to find an optimal balance between accuracy, model complexity, and structural diversity.

## The 3 Objectives of the Pareto Function

### 1. Objective $f_1$: Segmentation Error (Accuracy)
This objective is designed to ensure the model produces accurate segmentation results.
* **Implementation:** It is directly calculated as the **Dice Loss** (`f1 = dice_loss`) on the validation queue during the architecture search step. 
* **Goal:** Minimize the loss (which corresponds to maximizing the Dice score) to find an architecture that accurately segments the input data.

### 2. Objective $f_2$: Model Complexity
This objective penalizes overly complex architectures to promote efficiency and reduce computational cost, particularly focusing on the transformer connections.
* **Implementation:** It uses Gumbel-Softmax sampling to estimate the probability of each transformer connection being active ($p_i$). 
* **Calculation:** The complexity is calculated as a balanced mix of two ratios (50% each):
  1. **Connection Ratio:** The expected number of active transformer connections divided by the total possible connections.
  2. **Computational Complexity Ratio:** The sum of the expected complexity for each connection (`p_i * expected_complexity_i`). The calculation also incorporates a **positional bias factor** (`args.positional_bias_factor`), which slightly alters the cost based on the depth/position of the connection in the network to break symmetry.
* **Goal:** Minimize to favor lighter models with fewer, but more meaningful, transformer connections.

### 3. Objective $f_3$: Architecture Diversity Penalty
This objective helps the search algorithm make decisive architecture choices (e.g., turning a connection explicitly ON or OFF) rather than getting stuck in a continuous "maybe" state (e.g., probability ~0.5).
* **Implementation:** It is calculated based on the probabilities of the transformer connections (`probs_on`). There are four configurable ways to calculate this diversity penalty, selectable via `args.diversity_loss_type`:
  1. **`indecision` (default):** Penalizes probabilities that are close to `0.5` by computing the absolute distance from `0.5`. 
  2. **`entropy`:** Uses binary entropy loss, encouraging the probabilities to become strictly binary (`0` or `1`).
  3. **`variance`:** Maximizes the variance among probabilities. Lower variance produces a higher penalty, encouraging different connections to have distinctly different likelihoods.
  4. **`repulsion`:** Penalizes probabilities that are too close to each other mathematically using an exponential function.

## Handling Unstable/Imbalanced Dataset Labels: Weighted BCE Loss

In medical image segmentation and similar tasks, datasets often suffer from severe class imbalance (e.g., the target lesion or organ is extremely small compared to the background). This "unstable label" scenario can cause a standard loss function to collapse, resulting in a model that simply predicts the background everywhere to achieve a high apparent accuracy.

To counteract this, the codebase uses a specialized **Weighted BCE + Dice Loss** (`WeightedBCEDiceLoss` in `utils/losses.py`). 

### How Weighted BCE Loss Works
The `WeightedBCEDiceLoss` combines standard Dice Loss with a dynamically weighted Binary Cross-Entropy (BCE) Loss:

1. **Automatic Class Balancing:** By default (`auto_weight=True`), the loss function calculates the foreground ratio (`fg_ratio`) dynamically for each batch.
   `fg_ratio = target.mean()` (the percentage of pixels belonging to the target class).
2. **Dynamic Positive Weight:** It calculates a `pos_weight` to amplify the penalty for misclassifying the foreground:
   `pos_weight = (1 - fg_ratio) / fg_ratio` (which is effectively `#background / #foreground`).
3. **Clamping for Stability:** To prevent extreme gradients if the target is too small or absent, the `fg_ratio` is clamped between 0.001 and 0.999, and the `pos_weight` is clamped between 1.0 and 100.0.
4. **Weighted BCE Calculation:** The `pos_weight` is applied directly to the BCE calculation (`F.binary_cross_entropy_with_logits`). This forces the model to treat foreground errors more severely than background errors, directly preventing the all-background collapse.

You can configure this behavior in the training script arguments using `--loss weighted_bcedice`, `--weighted_bce_weight`, `--weighted_dice_weight`, and optionally disable dynamic weighting with `--disable_auto_pos_weight` to use a `--fixed_pos_weight` instead.

---

## Combining the Objectives (Scalarization)

Since standard gradient descent optimizes a single scalar loss, the 3 objectives are combined into a single architecture loss (`a_loss`) using a scalarization method configurable via `args.pareto_scalarization`:

1. **`weighted_sum` (default):** A linear combination of the objectives: `Loss = w1*f1 + w2*f2 + w3*f3`. 
   * The weights are defined by arguments: `args.pareto_weight_dice`, `args.pareto_weight_complexity`, and `args.pareto_weight_connection`. The algorithm automatically normalizes these weights so they sum to `1.0`.
2. **`tchebycheff`:** A min-max approach that minimizes the maximum weighted deviation from the ideal point (0): `Loss = max(w1*f1, w2*f2, w3*f3)`. This is often better for non-convex Pareto fronts.
3. **`augmented_tchebycheff`:** Similar to standard Tchebycheff, but adds a small penalty term proportional to the sum of all objectives to prevent weak Pareto optimal solutions.

## Summary of Key CLI Arguments for Pareto Configuration
When running the search script, you can control the Pareto behavior with these arguments:
* `pareto_weight_dice` (default: 0.4): Weight for $f_1$ (Accuracy)
* `pareto_weight_complexity` (default: 0.4): Weight for $f_2$ (Complexity)
* `pareto_weight_connection` (default: 0.2): Weight for $f_3$ (Diversity)
* `diversity_loss_type`: Choose between `indecision`, `entropy`, `variance`, or `repulsion`.
* `pareto_scalarization`: Choose between `weighted_sum`, `tchebycheff`, or `augmented_tchebycheff`.
* `gumbel_temperature`: Controls how discrete the sampling of connections is during the complexity calculation.
* `positional_bias_factor`: Adds a cost bias based on the connection's depth.
