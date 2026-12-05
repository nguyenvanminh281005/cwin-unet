# FAQNAS: FLOPs-aware Hybrid Quantum Neural Architecture Search using Genetic Algorithm

Muhammad Kashif ∗†, Shaf Khalid∗†, Alberto Marchisio∗†, Nouhaila Innan∗†, Muhammad Shafique∗†

∗ eBrain Lab, Division of Engineering, New York University Abu Dhabi, PO Box 129188, Abu Dhabi, UAE

† Center for Quantum and Topological Systems, NYUAD Research Institute, New York University Abu Dhabi, UAE

Emails: {muhammadkashif, sk10741, alberto.marchisio, nouhaila.innan, muhammad.shafique}@nyu.edu

Abstract—Hybrid Quantum Neural Networks (HQNNs), which combine parameterized quantum circuits with classical neural layers, are emerging as promising models in the noisy intermediate-scale quantum (NISQ) era. While quantum circuits are not naturally measured in floating point operations (FLOPs), most HQNNs (in NISQ era) are still trained on classical simulators where FLOPs directly dictate runtime and scalability. Hence, FLOPs represent a practical and viable metric to measure the computational complexity of HQNNs. In this work, we introduce FAQNAS, a FLOPs-aware neural architecture search (NAS) framework that formulates HQNN design as a multi-objective optimization problem balancing accuracy and FLOPs. Unlike traditional approaches, FAQNAS explicitly incorporates FLOPs into the optimization objective, enabling the discovery of architectures that achieve strong performance while minimizing computational cost. Experiments on five benchmark datasets (MNIST, Digits, Wine, Breast Cancer, and Iris) show that quantum FLOPs dominate accuracy improvements, while classical FLOPs remain largely fixed. Pareto-optimal solutions reveal that competitive accuracy can often be achieved with significantly reduced computational cost compared to FLOPs-agnostic baselines. Our results establish FLOPs-awareness as a practical criterion for HQNN design in the NISQ era and as a scalable principle for future HQNN systems.

Parameter Update

*Fig. 1: An illustration of a Hybrid Quantum Neural Network architecture. Typically Parametrized Quantum Circuits are sandwiched between classical neuron layers with classical optimization loop.*

feasibility, memory footprint, and scalability [19]. Even when real quantum hardware is used for circuit execution, the hybrid training loop, including gradient estimation, optimization, and loss evaluation, remains largely classical and FLOPs-intensive. Thus, FLOPs provide a practical and unifying measure of computational cost in HQNNs. [URL 🔗](#page-0)

## Index Terms—Quantum Machine Learning, Hybrid Quantum Neural Networks, FLOPs, Quantum Neural Architecture Search

Beyond their current role in simulation, FLOPs-aware principles also have forward-looking relevance. As hybrid workloads increasingly integrate quantum processors with large-scale classical infrastructures, the classical component will remain an indispensable bottleneck, from data encoding to iterative optimization. FLOPs-aware design therefore serves as a hardware-agnostic efficiency metric, guiding architectures that are not only viable for present-day simulators but also scalable for future hybrid quantum–classical deployments. Motivated by these observations, this work investigates the FLOPs-aware search of HQNN architectures under two objectives: minimizing FLOPs and maximizing accuracy. By framing HQNN design as a multi-objective optimization problem, we use genetic algorithm [20], and aim to uncover trade-offs that illuminate the balance between efficiency and performance in hybrid models. To demonstrate generality, we evaluate our approach on five benchmark datasets of varying complexity: Iris and Wine (structured, small-scale datasets), Breast Cancer and Digits (medium- scale datasets), and MNIST (a canonical image classification task)1. These datasets allow us to examine how optimal HQNN architectures adapt across problem domains and scales, providing insights into resource-efficient design for both simulators and emerging hardware. [URL 🔗](#page-0)

## I. INTRODUCTION

The rapid advancement of quantum computing has spurred significant interest in Quantum Machine Learning (QML) as a paradigm that may offer computational advantages over classical methods in the near term [1], [2]. Hybrid Quantum Neural Networks (HQNNs), which integrate parameterized quantum circuits (PQCs) with classical neural layers (Fig. 1), have emerged as promising candidates for leveraging noisy intermediate-scale quantum (NISQ) devices [3]. These architectures combine the representational power of quantum states with the scalability of classical models, making them attractive for practical learning tasks [4]. However, the design of effective HQNN architectures remains a non-trivial challenge. Unlike classical deep learning, where architecture search has been extensively studied [5], [6], architecture design in HQNNs is still relatively underexplored. Existing efforts in quantum architecture search have primarily targeted performance optimization, either by customizing circuit designs for specific devices or by developing strategies to mitigate hardware noise and scalability constraints, with the aim of achieving higher accuracy [7]–[12]. As most of these approaches are performance-oriented, our methodology fills this gap by giving equal importance to predictive accuracy and computational resource efficiency, thereby enabling a more balanced design. [URL 🔗](#page-0)

As HQNNs continue to evolve, a central question emerges: how can we design architectures that deliver competitive performance while keeping computational demands manageable? In practice, model selection for HQNNs involves conflicting objectives. On one hand, increasing the number of trainable parameters or circuit depth can improve expressivity and classification performance [13]. On the other hand, deeper circuits and larger parameter spaces are costly as they exacerbate barren plateaus in the optimization landscape and introduce significant computational overhead [14]–[18]. This overhead is particularly critical in the NISQ era, where most HQNNs are trained and benchmarked on classical simulators. In such settings, floating-point operations (FLOPs) directly determine runtime [URL 🔗](#page-0)

## A. Our Contributions

Our contributions are summarized as follows:

- Motivation for FLOPs-aware HQNNs: We argue for the relevance of FLOPs-aware design in HQNNs, showing how FLOPs serve as a practical metric for simulator-based training in the NISQ era and as a guiding principle for scalable quantum–classical integration.

- FLOPs-aware NAS framework: We develop a multi-objective neural architecture search (NAS) framework that explicitly incorporates FLOPs into the optimization process, balancing predictive accuracy with computational efficiency for HQNNs.

1Although relatively small in scale, these datasets are widely adopted in the QML community as standard benchmarks. The use of larger datasets is generally infeasible due to the prohibitive computational overhead associated with simulating quantum circuits, where the cost grows exponentially with the number of qubits and training iterations.


*Fig. 2: Our Methodology for FLOPs-aware Hybrid Quantum Neural Network (HQNN) architecture search. Candidate HQNNs are evaluated on accuracy and FLOPs across multiple datasets. The search evolves quantum layer configurations (encoding, qubits, gates, entanglement, depth) from a space of 23, 328 combinations using non-dominated sorting, crossover, and mutation. Pareto-optimal architectures are identified to balance performance and efficiency.*

- Dataset-driven evaluation: We apply our FLOPs-aware HQNN search to five benchmarks (MNIST, Digits, Wine, Breast Cancer, and Iris), demonstrating how FLOPs-aware optimization adapts to dataset complexity and identifies Pareto-optimal architectures.

- Insights into FLOPs–accuracy trade-offs: Our analysis highlights that classical FLOPs remain mostly fixed by design, while quantum FLOPs drive accuracy improvements, and shows how FLOPs- awareness helps avoid over-provisioned architectures.

- Blueprint for resource-efficient HQNNs: We provide a principled approach for designing hybrid networks that balance accuracy and efficiency, offering practical benefits for simulation-based exploration today and scalable deployment strategies for future quantum–classical computing.

By addressing both performance and resource considerations, our study sheds light on the practical design space of HQNNs. We anticipate that this work will contribute to the growing discourse on making QML models not only accurate but also hardware-efficient and trainable in realistic settings.

## II. OUR METHODOLOGY

## A. Objective

The primary objective of the proposed framework is to systematically explore and identify HQNN architectures that achieve a favorable balance between accuracy and computational efficiency. Specifically, the framework aims to maximize model performance while simultaneously minimizing resource consumption in terms of FLOPs. By incorporating Pareto-based multi-objective optimization, the methodology ensures that the selected architectures are not only accurate but also scalable and practical for deployment in resource- constrained environments.

## B. Datasets

To evaluate the effectiveness and generalizability of the proposed framework, we employed five widely used benchmark datasets that vary in complexity and dimensionality:

## 1) MNIST Handwritten Digits Dataset

The MNIST dataset [21]is a large-scale benchmark consisting of 70, 000 grayscale images of handwritten digits (0–9), each with a resolution of 28 × 28 pixels. It includes 10 output classes, corresponding to the ten digit categories. The models are trained on [URL 🔗](#page-0)

60, 000 images and tested on 10, 000 images. It serves as a standard dataset for image classification tasks and provides a relatively high- dimensional feature space, which is suitable for testing the scalability of HQNN architectures.

## 2) Digits Dataset

The Digits dataset [22] is a medium-scale benchmark comprising 1, 797 grayscale images of handwritten digits (0–9). Each image has a resolution of 8×8 pixels, yielding a significantly lower-dimensional feature space compared to MNIST’s 28 × 28 resolution. The dataset includes 10 output classes, corresponding to the digit categories. Unlike MNIST, which contains 70, 000 samples and serves as a high-dimensional benchmark for large-scale image classification, the Digits dataset is relatively small in size and dimensionality. This makes it particularly useful for rapid prototyping and low-resource experimentation with HQNN architectures, while MNIST is better suited for evaluating scalability under more complex input spaces. [URL 🔗](#page-0)

## 3) Iris Flower Dataset

The Iris dataset [22] is a classical benchmark in ML comprising 150 samples from three species of Iris flowers (setosa, versicolor, and virginica). Each sample is represented by four numerical features: sepal length, sepal width, petal length, and petal width. Its small size (3 classes) and low dimensionality make it particularly useful for testing the behavior of HQNNs in constrained feature spaces. [URL 🔗](#page-0)

## 4) Wine Dataset

The Wine dataset [22] contains 178 samples of three wine cultivars. Each sample is described by 13 continuous physicochemical features, such as alcohol content, flavanoids, and color intensity. This dataset includes 3 classes, corresponding to the wine cultivars, and represent a medium-sized classification challenge and enables assessment of the framework on structured tabular data. [URL 🔗](#page-0)

## 5) Breast Cancer Dataset

The Breast Cancer Wisconsin Diagnostic dataset [22] consists of 569 samples describing cell nuclei features computed from digitized images of breast tissue. Each sample is characterized by 30 real-valued features, which capture properties such as radius, texture, perimeter, area, and smoothness of the cell nuclei. The dataset is divided into two output classes: malignant and benign tumors. It is a well-established benchmark for binary classification tasks in biomedical ML. The [URL 🔗](#page-0)


*Fig. 3: An Illustration of Entanglement Topology used in this paper. (a) Linear Topology (b) Circular Topology.*

relatively small number of samples, combined with a moderate feature dimension, makes it a useful dataset for testing the generalization ability of HQNNs under constrained data availability.

Collectively, these datasets cover a diverse range of modalities, images, low-dimensional tabular data, and medium-dimensional physicochemical data, thereby providing a comprehensive testbed for evaluating the trade-offs between accuracy and resource efficiency in HQNN architectures.

## C. HQNN Architecture

The HQNN architecture that we consider has three components (as shown in Fig. 1), details of which are presented below: [URL 🔗](#page-0)

- 1) Classical Pre-processing: The classical front-end consists of a fully connected (linear) layer that prepares raw input data for quantum processing. Given an input sample represented as a feature vector of dimensionality d, this layer projects it onto an nqubits- dimensional feature space through multiplication with a weight matrix of size d×nqubits. The resulting vector of length nqubits serves as the embedding that is fed into the quantum layer. This linear transformation serves a dual purpose: dimensionality reduction for high-dimensional inputs and feature expansion for low-dimensional inputs, thereby aligning the data representation with the quantum circuit size.

- 2) Quantum Layers: The quantum layer forms the core of the hybrid architecture and is implemented using PennyLane as a QNode wrapped as a PyTorch layer2, enabling seamless integration with classical optimization routines. The input vector from the front-end is embedded into the quantum state using one of two encoding strategies: angle embedding or amplitude embedding (Eq. (1) and Eq. (2), respectively), as selected by the Genetic Algorithm (GA). The PQC then applies up to a configurable number of layers of parameterized single-qubit rotations. For each qubit and each layer, the GA selects the gate type from the set {RX(θ), RY(θ), RZ(θ)}. The rotation angles are trainable parameters organized in a tensor of shape (max layers, nqubits). [URL 🔗](#page-0)

Entanglement is introduced to capture correlations across qubits. Depending on the GA configuration, one or more rounds of entangling operations are applied in either a linear or circular topology (Fig. 3), using two-qubit gates chosen from {CNOT, CZ}. [URL 🔗](#page-0)

Finally, measurement is performed in the computational basis: the expectation value of the Pauli-Z operator is obtained for each qubit, resulting in an nqubits-dimensional feature vector. This vector represents the quantum-transformed embedding and is passed to the classical post-processing stage.

- 3) Classical Post-Processing: The classical post-processing module is responsible for mapping the quantum-transformed feature vector to the final prediction space. A fully connected layer projects the nqubits-dimensional output into a vector of logits corresponding to the number of classes in the target dataset. A log-softmax activation is applied to convert the logits into log-probabilities, which are then used for training and evaluation through a negative log-likelihood (NLL) loss.

## D. Genetic Algorithm

Genetic algorithms (GAs) are powerful evolutionary optimization techniques inspired by natural selection and survival of the fittest. Among them, the Non-dominated Sorting Genetic Algorithm II (NSGA-II) has emerged as one of the most widely adopted approaches for solving multi-objective optimization problems [23]. NSGA-II efficiently balances convergence toward the Pareto-optimal front with diversity preservation using mechanisms such as fast non-dominated sorting, elitism, and crowding distance. Its computational efficiency and robustness make it particularly suitable for complex, real-world applications where trade-offs among conflicting objectives must be carefully managed. By maintaining a diverse set of high-quality solutions, NSGA-II provides researchers and practitioners with deeper insights into the optimization landscape. [URL 🔗](#page-0)

*TABLE I: Search space specifications for genetic algorithm encoding*

| Parameter | Values |
| --- | --- |
| Number of Qubits (nqubits) | {2, 3, 4, 5, 6, 7, 8, 9, 10} |
| Embedding Method | {Angle, Amplitude} |
| Parameterized Rotation Gates | {RX(θ), RY(θ), RZ(θ)} |
| Entangling Gate | {CNOT, CZ} |
| Entanglement Topology | {Linear, Circular} |
| Number of Layers | {1, 2, 3, 4} |

## 1) Initial Specifications

In the proposed FAQNAS framework, each individual in the population is encoded as a chromosome where the genes correspond to quantum circuit hyperparameters. The search space is defined over several quantum-specific parameters that form the genetic material. The number of qubits is varied from 2 to 10, enabling exploration of scalability across circuit widths. For classical to quantum data embedding, two schemes are considered: angle embedding and amplitude embedding, which encode classical data into quantum states with different resource requirements.

Entangling operations are introduced by both gate type, either CNOT or CZ, and entanglement topology, chosen from linear or circular connectivity. The number of entangling layers is allowed to vary from 1 to 4, thereby controlling circuit depth and entanglement capacity. Additionally, parameterized rotation gates are randomly drawn from the set {RX(θ), RY(θ), RZ(θ)}. Together, these parameters form the genes of the evolutionary search, where different combinations represent candidate architectures subject to optimization. The combination of these parameters yields a total search space of 23, 328 unique quantum circuit configurations. This structured representation ensures that the genetic algorithm can systematically evolve candidate HQNN architectures by recombining and mutating different parameter sets, while NSGA-II guides the search toward Pareto-optimal solutions with respect to accuracy and FLOPs. A summary of the specifications that govern the GA search space is presented in Table I. [URL 🔗](#page-0)

## 2) FAQNAS Workflow

The evolutionary process for identifying optimal HQNN architectures follows the Non-dominated Sorting Genetic Algorithm II (NSGA-II), the complete pseudocode of FAQNAS is presented below followed by a step-by-step explanation:


## FLOPs-Aware NSGA-II for HQNN Architecture Search

```
1: Inputs: pop size P, generations G, pc, pm, stagnation T, search
space S
2: Objectives: f(c) = (FQ, 1 − Accval, Params), with FQ =
max{FTotal −FClassical, 0}
3: P ← INITIALIZEPOPULATION(P, S)
4: for all c ∈ P do
5: c.f ← EVALUATE(c)
6: end for
7: F ← FASTNONDOMINATEDSORT(P);
COMPUTECROWDINGDISTANCE(F), ∀F ∈ F
8: F∗ prev ← rank-0 objective tuples; stagn ← 0
9: for g = 1 to G do
10: O ← ∅
11: for i = 1 to P do
12: p1 ← CROWDEDTOURNAMENTSELECT(P); p2 ←
CROWDEDTOURNAMENTSELECT(P)
13: c ← UNIFORMCROSSOVER(p1.c, p2.c) w.p. pc else p1.c
14: c ← POINTWISEMUTATE(c, pm, S)
15: c.f ← EVALUATE(c); O ← O ∪ {c}
16: end for
17: U ← P ∪ O; F← FASTNONDOMINATEDSORT(U)
18: Pnew ← ∅
19: for all F ∈ F do
20: COMPUTECROWDINGDISTANCE(F)
21: if |Pnew| + |F| ≤ P then
22: Pnew ← Pnew ∪ F
23: else
24: SORTBYCROWDINGDISTANCEDESC(F); take first
P − |Pnew|; break
25: end if
26: end for
27: P ← Pnew
28: F∗ ← rank-0 tuples of P; stagn ← stagn+1 if F∗ = F∗ prev
else 0; F∗ prev ← F∗
29: if stagn ≥ T then
30: break
31: end if
32: end for
33: Return: rank-0 Pareto set; Top-K; optional single compromise
(min ℓ2 after max-norm)
```

## a) Initialize Population

To start the search, an initial population is created, where each genome c independently samples each gene from Table I to produce a diverse starting pool. As the search progresses, all the candidate architectures are defined by a unique set of hyperparameters (embedding type, number of qubits, gate choices, entanglement structure, and layer depth) sampled from the search space. [URL 🔗](#page-0)

## b) Model Construction

For a given c, we build a three-stage HQNN similar to that shown in Fig. 1 and explained in Section II-C: (i) a classical linear (pre- processing) layer that flattens the input (e.g., 28×28 for MNIST) and projects to Rnqubits , (ii) a quantum module with the chosen feature map (Angle Embedding or Amplitude Embedding; for the latter we zero-pad and normalize to length 2nqubits ), L layers of per-wire single- qubit rotations with the specified gate types, and nent entangling layers under the selected topology; measurements are Z-expectations per qubit, and (iii) a linear classical (postprocessing) layer mapping Rnqubits → Rn (where n is number of classes in the dataset) followed by a negative log-likelihood (NLL) loss. [URL 🔗](#page-0)

## c) Training Protocol for Candidate Architectures

Each architecture in the population is trained on the selected datasets to evaluate its learning ability and generalization performance. We use Adam with a fixed learning rate (e.g., 10−3), batch size 64, and train each candidate 5 epochs. We report the best validation

accuracy (Accval) over epochs, to reduce variance from early-epoch noise. Random seeds are fixed for reproducibility.

## d) Cost measurement (FLOPs)

To make FLOPs comparable across candidates, we measure one- sample forward+backward cost with PyTorch profiler3. For each genome, (i) We run the full hybrid model to obtain total number FLOPs (FTotal) and (ii) run a classical-only baseline (pre and post-processing classical layers) to obtain the FLOPs consumption of classical layers FClassical. The quantum contribution is FQ = max{FTotal −FClassical, 0}. This isolates the incremental cost of the quantum layer while holding classical work constant except for the width of hidden layer coupling to nqubits. [URL 🔗](#page-0)

## e) Multi-objective formulation

The trained networks are then assessed with respect to the optimization objectives: maximizing classification accuracy and minimizing FLOPs. We minimize the vector (FQ, 1−Accval, Params). The first term embodies the FLOPs-aware design principle and the second preserves predictive performance.

## f) Evolutionary search (NSGA-II)

- We initialize P genomes by uniform sampling of search space S and evaluate their objectives.

- Each generation uses crowded tournament selection (preferring lower rank, then larger crowding distance), uniform crossover with probability pc = 0.8, and per-gene pointwise mutation with probability pm = 0.2 drawn from the gene’s domain.

- Offspring are evaluated and merged with parents; we apply fast non- dominated sorting where the candidate solutions are ranked based on Pareto dominance to balance the trade-offs between multiple objectives. This ensures that solutions closer to the Pareto front are favored.

- Then the truncation is applied based on crowding-distance to retain P elites. The crowding distance measure preserves the diversity among non-dominated solutions and avoid premature convergence to a narrow set of architectures.

- We terminate after G = 8 generations or early if the rank-0 front remains unchanged for T = 2 consecutive generations.

## III. RESULTS AND DISCUSSION

We evaluated the proposed FLOPs-aware HQNN architecture search on five benchmark datasets: MNIST, Wine, Breast Cancer, Iris, and Digits. In all cases, the input and output layers were fixed, which are dependent on input size and number of classes in the dataset, respectively. The neurons in the first and only hidden layer scales with the number of qubits in the PQC. This ensures that the majority of variability explored during search was due to the quantum circuits, making FLOPs-awareness a central criterion in guiding efficient architecture discovery. All candidate architectures were trained for 5 epochs using the Adam optimizer with a learning rate of 0.003, and a batch size of 64 across all datasets. Figures 4-8 present the results, where accuracy is plotted against classical, quantum, and total FLOPs. Candidate architectures are shown in purple, while Pareto-optimal points are highlighted in gold. [URL 🔗](#page-0)

## A. Results on MNIST Dataset

For the MNIST dataset, a clear dependence on computational cost is observed, as shown in Fig. 4. Architectures with low FLOPs, particularly on the classical side, achieve accuracies below 50%, but performance improves steadily with increasing computational budgets. Accuracy rises above 80% once classical FLOPs exceed 104, with further gains obtained primarily through quantum FLOPs. The [URL 🔗](#page-0)


*Fig. 4: Accuracy versus computational cost for candidate HQNN architectures on the MNIST dataset. Each panel shows accuracy as a function of (left) classical FLOPs, (middle) quantum FLOPs, and (right) total FLOPs. Purple dots represent all candidate architectures while gold stars denote Pareto-optimal solutions.*

*Fig. 5: Accuracy versus computational cost for candidate HQNN architectures on the Digits dataset. Each panel shows accuracy as a function of (left) classical FLOPs, (middle) quantum FLOPs, and (right) total FLOPs. Purple dots represent all candidate architectures while gold stars denote Pareto-optimal solutions.*

quantum FLOPs plot reveals a sharper trend, where accuracy increases significantly around 104 FLOPs and plateaus near 90% beyond 105 FLOPs. The total FLOPs plot closely follows the quantum FLOPs trend, underscoring that accuracy gains in MNIST are driven primarily by quantum circuit complexity. The Pareto-optimal points highlight that high accuracy can be obtained without resorting to the most resource-intensive solutions, confirming the benefit of FLOPs-aware optimization in balancing accuracy and efficiency.

## B. Results on Digits Dataset

The Digits dataset presents a distinct behavior compared to the MNIST, as shown in Fig. 5. Accuracy improves rapidly with small increases in quantum FLOPs, surpassing 90% at budgets of 103–104. Beyond this point, performance quickly saturates near 100%, and larger circuits provide no additional benefit. The classical FLOPs distribution shows Pareto-optimal points at both low and high FLOPs, but with no strong dependency between accuracy and cost. The total FLOPs plot is sharply defined, with a clear Pareto front demonstrating that many architectures achieve maximal accuracy at substantially lower FLOPs. These results indicate that for moderately complex datasets like Digits, FLOPs-aware search is highly effective at identifying compact and efficient HQNN architectures without compromising performance. [URL 🔗](#page-0)

## C. Results on Iris Dataset

For the Iris dataset, accuracy outcomes vary widely, ranging from 40% to above 90% across candidate architectures, as presented in Fig. 6. Interestingly, the classical FLOPs plot shows that several Pareto-optimal architectures achieving high accuracy are found at very low computational budgets, suggesting that classical overhead is not a limiting factor for this dataset. The quantum FLOPs results reveal that strong performance can be achieved at both low and high FLOPs, although many mid-range FLOPs architectures perform inconsistently. The total FLOPs distribution reinforces the importance of careful search: FLOPs-aware optimization identifies efficient solutions that avoid wasted resources while still delivering high accuracy. This variability illustrates that, for simple datasets such as Iris, careful [URL 🔗](#page-0)

selection of quantum circuits plays a disproportionately important role in determining performance.

## D. Results on Wine Dataset

On the Wine dataset, the trade-off between FLOPs and accuracy is not very straightforward (Fig. 7). Candidate architectures span a broad accuracy range from 30% to nearly 100%, and high-accuracy models emerge even at modest computational budgets. The classical FLOPs plot shows that efficient solutions exist with relatively low costs, while the quantum FLOPs plot reveals a smoother trend where accuracy improves gradually but not monotonically with increased FLOPs. The total FLOPs distribution confirms that excessive computational budgets are not strictly necessary, as several Pareto-optimal solutions achieve >90% accuracy while incurring far fewer FLOPs than the most complex architectures. These results indicate that for smaller datasets like Wine, FLOPs-aware search is critical for uncovering efficient solutions that avoid over-provisioned quantum circuits. [URL 🔗](#page-0)

## E. Results on Breast Cancer Dataset

The Breast Cancer dataset exhibits a different trend, shown in Fig. 8. Many candidate architectures already achieve strong performance, with accuracies above 70% even at low FLOPs. Both the quantum and total FLOPs plots reveal a dense cluster of solutions achieving 90–95% accuracy across a wide FLOPs range. Classical FLOPs remain relatively uninformative, as even minimal classical cost yields strong performance. The Pareto-optimal front shows that high accuracy can be sustained at low or moderate FLOPs, reflecting the dataset’s relatively low complexity. In this case, FLOPs-aware search demonstrates its strength in identifying minimal architectures that retain high accuracy, confirming that more complex solutions are unnecessary. [URL 🔗](#page-0)

## F. Comparative Analysis

A comparative analysis across datasets highlights several consistent trends. Accuracy generally increases with FLOPs but saturates after a dataset-dependent threshold. Large-scale datasets such as MNIST require higher FLOPs budgets to reach strong performance, while moderate datasets like Digits achieve near-maximum accuracy with


*Fig. 6: Accuracy versus computational cost for candidate HQNN architectures on the Iris dataset. Each panel shows accuracy as a function of (left) classical FLOPs, (middle) quantum FLOPs, and (right) total FLOPs. Purple dots represent all candidate architectures while gold stars denote Pareto-optimal solutions.*

100

*Fig. 7: Accuracy versus computational cost for candidate HQNN architectures on the Wine dataset. Each panel shows accuracy as a function of (left) classical FLOPs, (middle) quantum FLOPs, and (right) total FLOPs. Purple dots represent all candidate architectures while gold stars denote Pareto-optimal solutions.*

*Fig. 8: Accuracy versus computational cost for candidate HQNN architectures on the Breast Cancer dataset. Each panel shows accuracy as a function of (left) classical FLOPs, (middle) quantum FLOPs, and (right) total FLOPs. Purple dots represent all candidate architectures; gold stars denote Pareto-optimal solutions.*

relatively few FLOPs. Smaller and simpler datasets, including Wine, Breast Cancer, and Iris, frequently yields efficient solutions that achieve high accuracy at surprisingly low FLOPs, though with more variability in performance among candidate architectures. In all cases, improvements in accuracy are primarily driven by quantum FLOPs, since classical FLOPs remain largely fixed due to the constrained design of classical layers. Overall, these results demonstrate that FLOPs-aware HQNN search consistently identifies architectures that balance accuracy and computational efficiency. The Pareto fronts across datasets confirm that strong performance can be obtained without over-provisioning FLOPs, with dataset complexity dictating the threshold at which additional FLOPs cease to provide accuracy gains. The findings underscore the importance of incorporating FLOPs-awareness into HQNN search, as it not only enables scalable optimization for large datasets but also prevents wasted computational resources for simpler ones.

## IV. CONCLUSION

We presented a FLOPs-aware NAS framework for HQNNs, addressing the challenge of designing models that are both accurate and computationally efficient. By explicitly considering FLOPs alongside

accuracy, our approach uncovers Pareto-optimal architectures that balance performance with resource cost. Results across five datasets highlight that accuracy improvements are primarily driven by quantum FLOPs, while classical FLOPs remain fixed and less influential in a hybrid setting. Importantly, FLOPs-aware analysis identifies dataset- specific thresholds beyond which additional FLOPs yield no further accuracy gains, preventing over-provisioned designs. This reveals a key intuition about HQNNs: their efficiency depends not on maximizing circuit size, but on identifying the smallest quantum circuit that reaches the accuracy plateau for a given problem. These findings underscore that FLOPs-aware design is essential for NISQ-era HQNNs, providing immediate benefits for simulator-based exploration and forward-looking value for scalable quantum–classical computing.