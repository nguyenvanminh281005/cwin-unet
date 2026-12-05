"""
NSGA-II Multi-Objective Evolutionary Architecture Search for CWin-UNet
Incorporates principles from FAQNAS (FLOPs-aware Multi-objective Genetic Algorithm)
with Supernet weight inheritance and BatchNorm (BN) Calibration.

Objectives (to minimize):
1. Error: f1 = 1 - Validation Dice
2. Computational complexity: f2 = FLOPs (GMac) via ArchitectureComplexityLUT
3. Parameter footprint: f3 = Params (M) via ArchitectureComplexityLUT
"""

import os
import json
import copy
import time
import math
import random
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .performance_indicators import BinaryIndicatorsMetric, AverageMeter


class ArchitectureIndividual:
    """
    Chromosome representation of a candidate discrete architecture.
    """
    def __init__(self,
                 normal_ops: List[int],
                 down_ops: List[int],
                 up_ops: List[int],
                 trans_conns: List[int],
                 trans_configs: List[int]):
        self.normal_ops = list(normal_ops)
        self.down_ops = list(down_ops)
        self.up_ops = list(up_ops)
        self.trans_conns = list(trans_conns)
        self.trans_configs = list(trans_configs)

        # Evaluation results
        self.val_dice: float = 0.0
        self.val_jaccard: float = 0.0
        self.val_loss: float = 0.0
        self.val_accuracy: float = 0.0
        self.flops_g: float = 0.0
        self.params_m: float = 0.0
        self.vram_mb: float = 0.0

        # Multi-objective vector: (1 - Dice, FLOPs, Params) - all to minimize
        self.objectives: Tuple[float, float, float] = (1.0, 0.0, 0.0)

        # NSGA-II metadata
        self.rank: int = 0
        self.crowding_distance: float = 0.0
        self.domination_count: int = 0
        self.dominated_solutions: List['ArchitectureIndividual'] = []

    def gene_signature(self) -> str:
        """Unique hashable signature of genetic code to avoid redundant evaluations."""
        return f"N:{self.normal_ops}_D:{self.down_ops}_U:{self.up_ops}_C:{self.trans_conns}_CFG:{self.trans_configs}"

    def dominates(self, other: 'ArchitectureIndividual') -> bool:
        """
        Pareto dominance check: self dominates other iff:
        self is no worse than other in all objectives, and strictly better in at least one.
        """
        not_worse = all(s <= o for s, o in zip(self.objectives, other.objectives))
        strictly_better = any(s < o for s, o in zip(self.objectives, other.objectives))
        return not_worse and strictly_better

    def clone(self) -> 'ArchitectureIndividual':
        new_ind = ArchitectureIndividual(
            normal_ops=self.normal_ops,
            down_ops=self.down_ops,
            up_ops=self.up_ops,
            trans_conns=self.trans_conns,
            trans_configs=self.trans_configs,
        )
        new_ind.val_dice = self.val_dice
        new_ind.val_jaccard = self.val_jaccard
        new_ind.val_loss = self.val_loss
        new_ind.val_accuracy = self.val_accuracy
        new_ind.flops_g = self.flops_g
        new_ind.params_m = self.params_m
        new_ind.vram_mb = self.vram_mb
        new_ind.objectives = self.objectives
        new_ind.rank = self.rank
        new_ind.crowding_distance = self.crowding_distance
        return new_ind

    def to_dict(self) -> Dict:
        return {
            'normal_ops': self.normal_ops,
            'down_ops': self.down_ops,
            'up_ops': self.up_ops,
            'trans_conns': self.trans_conns,
            'trans_configs': self.trans_configs,
            'val_dice': float(self.val_dice),
            'val_jaccard': float(self.val_jaccard),
            'val_loss': float(self.val_loss),
            'val_accuracy': float(self.val_accuracy),
            'flops_g': float(self.flops_g),
            'params_m': float(self.params_m),
            'vram_mb': float(self.vram_mb),
            'objectives': [float(x) for x in self.objectives],
            'rank': int(self.rank),
            'crowding_distance': float(self.crowding_distance),
        }


class SearchSpace:
    """
    Search space metadata and bounds for CWin-UNet.
    """
    def __init__(self,
                 meta_node_num: int = 4,
                 layers: int = 7,
                 transformer_type: str = 'swin',
                 cnn_only: bool = False,
                 disable_conn0_trans: bool = True):
        self.meta_node_num = meta_node_num
        self.layers = layers
        self.num_connections = (layers - 1) // 2 if not cnn_only else 0
        self.transformer_type = transformer_type
        self.cnn_only = cnn_only
        self.disable_conn0_trans = disable_conn0_trans

        # 14 edges for meta_node_num=4
        self.num_edges = sum(2 + i for i in range(meta_node_num))
        
        # Operation domain sizes
        self.num_normal_ops = 8    # CellPos (none, identity, cweight, dil_conv, dep_conv, conv, mbconv, lfe_block)
        self.num_down_ops = 6      # CellLinkDownPos (max_pool, down_cweight, down_dil_conv, down_dep_conv, down_conv, down_mbconv)
        self.num_up_ops = 5        # CellLinkUpPos (up_cweight, up_dep_conv, up_conv, up_dil_conv, up_mbconv)
        self.num_trans_configs = 4 # TRANSFORMER_CONFIG_CHOICES (4 choices)

    def sample_individual(self) -> ArchitectureIndividual:
        """Sample a completely random valid individual from the search space."""
        normal_ops = [random.randint(0, self.num_normal_ops - 1) for _ in range(self.num_edges)]
        down_ops = [random.randint(0, self.num_down_ops - 1) for _ in range(self.num_edges)]
        up_ops = [random.randint(0, self.num_up_ops - 1) for _ in range(self.num_edges)]

        if self.cnn_only or self.num_connections == 0:
            trans_conns = []
            trans_configs = []
        else:
            trans_conns = [random.randint(0, 1) for _ in range(self.num_connections)]
            if self.disable_conn0_trans and len(trans_conns) > 0:
                trans_conns[0] = 0  # Force conn 0 OFF (shallowest skip, highest resolution 128x128)
            trans_configs = [random.randint(0, self.num_trans_configs - 1) for _ in range(self.num_connections)]

        return ArchitectureIndividual(
            normal_ops=normal_ops,
            down_ops=down_ops,
            up_ops=up_ops,
            trans_conns=trans_conns,
            trans_configs=trans_configs,
        )


def uniform_crossover(parent1: ArchitectureIndividual,
                      parent2: ArchitectureIndividual,
                      pc: float = 0.8,
                      disable_conn0_trans: bool = True) -> ArchitectureIndividual:
    """
    Uniform crossover between two parent architectures with probability pc.
    Each gene has a 50% chance of coming from either parent.
    """
    if random.random() > pc:
        return parent1.clone()

    def _cross_list(l1, l2):
        return [g1 if random.random() < 0.5 else g2 for g1, g2 in zip(l1, l2)]

    child_normal = _cross_list(parent1.normal_ops, parent2.normal_ops)
    child_down = _cross_list(parent1.down_ops, parent2.down_ops)
    child_up = _cross_list(parent1.up_ops, parent2.up_ops)
    child_conns = _cross_list(parent1.trans_conns, parent2.trans_conns)
    child_cfgs = _cross_list(parent1.trans_configs, parent2.trans_configs)

    if disable_conn0_trans and len(child_conns) > 0:
        child_conns[0] = 0

    return ArchitectureIndividual(
        normal_ops=child_normal,
        down_ops=child_down,
        up_ops=child_up,
        trans_conns=child_conns,
        trans_configs=child_cfgs,
    )


def pointwise_mutate(individual: ArchitectureIndividual,
                     search_space: SearchSpace,
                     pm: float = 0.2,
                     p_gene: float = 0.15) -> ArchitectureIndividual:
    """
    Pointwise mutation on an individual with probability pm.
    If triggered, each gene mutates with probability p_gene to a new random value.
    """
    if random.random() > pm:
        return individual

    mutated = individual.clone()

    # Mutate normal cell ops
    for i in range(len(mutated.normal_ops)):
        if random.random() < p_gene:
            mutated.normal_ops[i] = random.randint(0, search_space.num_normal_ops - 1)

    # Mutate down cell ops
    for i in range(len(mutated.down_ops)):
        if random.random() < p_gene:
            mutated.down_ops[i] = random.randint(0, search_space.num_down_ops - 1)

    # Mutate up cell ops
    for i in range(len(mutated.up_ops)):
        if random.random() < p_gene:
            mutated.up_ops[i] = random.randint(0, search_space.num_up_ops - 1)

    # Mutate transformer connections (toggle 0 <-> 1)
    for i in range(len(mutated.trans_conns)):
        if getattr(search_space, 'disable_conn0_trans', True) and i == 0:
            mutated.trans_conns[0] = 0
            continue
        if random.random() < p_gene:
            mutated.trans_conns[i] = 1 - mutated.trans_conns[i]

    # Mutate transformer configurations
    for i in range(len(mutated.trans_configs)):
        if random.random() < p_gene:
            mutated.trans_configs[i] = random.randint(0, search_space.num_trans_configs - 1)

    return mutated


# ========================================================================================
# NSGA-II SORTING AND SELECTION
# ========================================================================================

def fast_non_dominated_sort(population: List[ArchitectureIndividual]) -> List[List[ArchitectureIndividual]]:
    """
    Deb's Fast Non-Dominated Sorting algorithm (O(M * N^2)).
    Partitions population into non-dominated Pareto fronts: F1, F2, ...
    """
    fronts: List[List[ArchitectureIndividual]] = [[]]

    for p in population:
        p.dominated_solutions = []
        p.domination_count = 0

        for q in population:
            if p.dominates(q):
                p.dominated_solutions.append(q)
            elif q.dominates(p):
                p.domination_count += 1

        if p.domination_count == 0:
            p.rank = 0
            fronts[0].append(p)

    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in p.dominated_solutions:
                q.domination_count -= 1
                if q.domination_count == 0:
                    q.rank = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    # Remove trailing empty front
    if len(fronts) > 0 and len(fronts[-1]) == 0:
        fronts.pop()

    return fronts


def compute_crowding_distance(front: List[ArchitectureIndividual]):
    """
    Computes crowding distance for individuals in a single front to maintain diversity.
    """
    l = len(front)
    if l == 0:
        return

    for ind in front:
        ind.crowding_distance = 0.0

    if l <= 2:
        for ind in front:
            ind.crowding_distance = float('inf')
        return

    num_objectives = len(front[0].objectives)

    for m in range(num_objectives):
        # Sort front by m-th objective
        front.sort(key=lambda ind: ind.objectives[m])

        # Boundary points get infinite distance
        front[0].crowding_distance = float('inf')
        front[-1].crowding_distance = float('inf')

        obj_min = front[0].objectives[m]
        obj_max = front[-1].objectives[m]
        obj_range = obj_max - obj_min

        if obj_range <= 1e-8:
            continue

        for i in range(1, l - 1):
            distance = (front[i + 1].objectives[m] - front[i - 1].objectives[m]) / obj_range
            front[i].crowding_distance += distance


def crowded_tournament_select(population: List[ArchitectureIndividual], k: int = 2) -> ArchitectureIndividual:
    """
    Crowded Tournament Selection operator:
    Prefers candidate with lower rank (better front).
    If ranks are tied, prefers candidate with higher crowding distance (less crowded).
    """
    candidates = random.sample(population, k)
    best = candidates[0]
    for other in candidates[1:]:
        if other.rank < best.rank:
            best = other
        elif other.rank == best.rank:
            if other.crowding_distance > best.crowding_distance:
                best = other
    return best


# ========================================================================================
# MODEL APPLICATION AND BN CALIBRATION
# ========================================================================================

def apply_individual_to_model(individual: ArchitectureIndividual, model: nn.Module):
    """
    Configures supernet alpha parameters deterministically so that
    only the individual's discrete operators and transformer connections are active.
    Sets model.gen_max_child_flag = True to enforce one-hot routing.
    """
    model_inner = model.module if hasattr(model, 'module') else model
    model_inner.gen_max_child_flag = True

    with torch.no_grad():
        # Set normal cell alphas
        if hasattr(model_inner, 'alphas_normal') and model_inner.alphas_normal is not None:
            model_inner.alphas_normal.fill_(-10.0)
            for edge_idx, op_idx in enumerate(individual.normal_ops):
                if edge_idx < model_inner.alphas_normal.shape[0] and op_idx < model_inner.alphas_normal.shape[1]:
                    model_inner.alphas_normal[edge_idx, op_idx] = 10.0

        # Set down cell alphas
        if hasattr(model_inner, 'alphas_down') and model_inner.alphas_down is not None:
            model_inner.alphas_down.fill_(-10.0)
            for edge_idx, op_idx in enumerate(individual.down_ops):
                if edge_idx < model_inner.alphas_down.shape[0] and op_idx < model_inner.alphas_down.shape[1]:
                    model_inner.alphas_down[edge_idx, op_idx] = 10.0

        # Set up cell alphas
        if hasattr(model_inner, 'alphas_up') and model_inner.alphas_up is not None:
            model_inner.alphas_up.fill_(-10.0)
            for edge_idx, op_idx in enumerate(individual.up_ops):
                if edge_idx < model_inner.alphas_up.shape[0] and op_idx < model_inner.alphas_up.shape[1]:
                    model_inner.alphas_up[edge_idx, op_idx] = 10.0

        # Set transformer connections
        if hasattr(model_inner, 'alphas_transformer_connections') and model_inner.alphas_transformer_connections is not None:
            if model_inner.alphas_transformer_connections.numel() > 0:
                model_inner.alphas_transformer_connections.fill_(-10.0)
                for conn_idx, is_on in enumerate(individual.trans_conns):
                    if conn_idx < model_inner.alphas_transformer_connections.shape[0]:
                        active_col = 1 if is_on else 0
                        model_inner.alphas_transformer_connections[conn_idx, active_col] = 10.0

        # Set transformer configurations
        if hasattr(model_inner, 'alphas_transformer_configs') and model_inner.alphas_transformer_configs is not None:
            if model_inner.alphas_transformer_configs.numel() > 0:
                model_inner.alphas_transformer_configs.fill_(-10.0)
                for conn_idx, cfg_idx in enumerate(individual.trans_configs):
                    if conn_idx < model_inner.alphas_transformer_configs.shape[0]:
                        cfg_idx = min(cfg_idx, model_inner.alphas_transformer_configs.shape[1] - 1)
                        model_inner.alphas_transformer_configs[conn_idx, cfg_idx] = 10.0



def calibrate_bn(model: nn.Module, train_queue, num_batches: int = 4, device: torch.device = torch.device('cpu')):
    """
    Recalculates BatchNorm running_mean / running_var for the currently active subnetwork
    (SPOS / Once-for-All practice to remove the ranking discrepancy of shared weights).

    The running stats are RESET first and re-estimated as a cumulative average over
    `num_batches` batches (momentum=None). Without the reset, the stats would stay a mix
    of the previously evaluated candidates and the ranking would depend on evaluation order.
    """
    if num_batches <= 0 or train_queue is None:
        return

    bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved_momentum = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average

    model.train()
    with torch.no_grad():
        for batch_idx, (input, target, _) in enumerate(train_queue):
            if batch_idx >= num_batches:
                break
            _ = model(input.to(device), target.to(device), criterion=None)

    for m, mom in zip(bn_layers, saved_momentum):
        m.momentum = mom


def evaluate_individual(individual: ArchitectureIndividual,
                        model: nn.Module,
                        train_queue,
                        val_queue,
                        lut,
                        criterion,
                        args,
                        num_bn_batches: int = 4,
                        max_val_batches: Optional[int] = None) -> ArchitectureIndividual:
    """
    Full evaluation of a candidate architecture:
    1. Fast discrete cost calculation via LUT (< 0.0001s) and check hard constraints.
    2. Activate discrete subnetwork on Supernet
    3. Calibrate BatchNorm statistics on training mini-batches (1-2s)
    4. Compute validation metrics (Dice, Jaccard, Loss) & track peak VRAM
    5. Construct multi-objective vector f(c) = (1 - Dice, FLOPs, Params)
    """
    # 1. Fast discrete cost calculation via LUT
    flops_g, params_m = lut.compute_discrete_cost(individual=individual, args=args)
    individual.flops_g = float(flops_g)
    individual.params_m = float(params_m)

    max_flops = float(getattr(args, 'nsga_max_flops', 8.0))
    if max_flops > 0 and flops_g > max_flops:
        # Constraint violated: bypass expensive and heavy GPU forward
        individual.val_loss = 10.0
        individual.val_dice = 0.0
        individual.val_jaccard = 0.0
        individual.val_accuracy = 0.0
        individual.vram_mb = 0.0
        individual.objectives = (float(1.0 + (flops_g - max_flops)), float(flops_g), float(params_m))
        return individual

    # 2. Activate subnetwork on supernet
    apply_individual_to_model(individual, model)

    # 3. BN Calibration & Memory Tracking
    use_cuda = torch.cuda.is_available() and 'cuda' in str(args.device)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(args.device)

    calibrate_bn(model, train_queue, num_batches=num_bn_batches, device=args.device)

    # 4. Validation evaluation
    model.eval()
    val_loss_meter = AverageMeter()
    metrics = BinaryIndicatorsMetric()

    with torch.no_grad():
        for batch_idx, (input, target, _) in enumerate(val_queue):
            if max_val_batches is not None and max_val_batches > 0 and batch_idx >= max_val_batches:
                break
            input = input.to(args.device)
            target = target.to(args.device)

            preds = model(input, target, criterion=None)
            preds = [pred.view(pred.size(0), -1) for pred in preds]
            target_flat = target.view(target.size(0), -1)

            if criterion is not None:
                try:
                    if getattr(args, 'deepsupervision', True):
                        loss = sum(criterion(pred, target_flat) for pred in preds)
                    else:
                        loss = criterion(preds[-1], target_flat)
                except Exception:
                    try:
                        target_4d = target.view(target.size(0), -1, target.size(-2), target.size(-1)) if target.dim() >= 3 else target
                        if getattr(args, 'deepsupervision', True):
                            loss = sum(criterion(pred.view_as(target), target) for pred in preds)
                        else:
                            loss = criterion(preds[-1].view_as(target), target)
                    except Exception:
                        loss = torch.tensor(0.0)
                val_loss_meter.update(loss.item() if isinstance(loss, torch.Tensor) else float(loss), 1)

            metrics.update(labels=target_flat, preds=preds[-1], n=1)

    mr, ms, mp, mf, mjc, md, macc = metrics.get_avg
    individual.val_loss = float(val_loss_meter.avg)
    individual.val_dice = float(md)
    individual.val_jaccard = float(mjc)
    individual.val_accuracy = float(macc)

    if use_cuda:
        individual.vram_mb = float(torch.cuda.max_memory_allocated(args.device) / (1024 * 1024))
    else:
        individual.vram_mb = 0.0

    # Multi-objective vector: all to be minimized!
    # f1: Error (1 - Dice)
    # f2: Computational cost (FLOPs in GMac)
    # f3: Parameter size (Params in M)
    individual.objectives = (float(1.0 - md), float(flops_g), float(params_m))

    return individual


# ========================================================================================
# NSGA-II OPTIMIZER COORDINATOR
# ========================================================================================

class NSGA2Optimizer:
    """
    Coordinator for FLOPs-aware NSGA-II Architecture Search on CWin-UNet Supernet.
    """
    def __init__(self,
                 model: nn.Module,
                 train_queue,
                 val_queue,
                 lut,
                 criterion,
                 args,
                 logger=None,
                 writer=None):
        self.model = model
        self.train_queue = train_queue
        self.val_queue = val_queue
        self.lut = lut
        self.criterion = criterion
        self.args = args
        self.logger = logger
        self.writer = writer

        # Search space setup
        self.max_flops = float(getattr(args, 'nsga_max_flops', 8.0))
        self.disable_conn0_trans = bool(getattr(args, 'disable_conn0_trans', True))

        self.search_space = SearchSpace(
            meta_node_num=getattr(args, 'meta_node_num', 4),
            layers=getattr(args, 'layers', 7),
            transformer_type=getattr(args, 'transformer_type', 'swin'),
            cnn_only=getattr(args, 'cnn_only', False),
            disable_conn0_trans=self.disable_conn0_trans,
        )

        # Evolutionary hyperparameters
        self.pop_size = getattr(args, 'nsga_pop_size', 40)
        self.generations = getattr(args, 'nsga_generations', 20)
        self.pc = getattr(args, 'nsga_crossover_prob', 0.8)
        self.pm = getattr(args, 'nsga_mutation_prob', 0.2)
        self.p_gene = getattr(args, 'nsga_mutation_gene_rate', 0.15)
        self.num_bn_batches = getattr(args, 'bn_cal_batches', 4)
        self.max_val_batches = getattr(args, 'nsga_val_batches', None)
        self.stagnation_limit = getattr(args, 'nsga_stagnation_limit', 5)

        # Cache of evaluated individuals to avoid redundant evaluation
        self.eval_cache: Dict[str, ArchitectureIndividual] = {}

    def _enforce_constraints(self, ind: ArchitectureIndividual) -> ArchitectureIndividual:
        """
        Enforces FLOPs constraint (<= max_flops) and conn0 constraint on CPU via LUT (<0.0001s).
        Repairs excessive FLOPs by progressively downgrading/disabling heavy ops and connections.
        """
        if self.disable_conn0_trans and len(ind.trans_conns) > 0:
            ind.trans_conns[0] = 0

        flops, _ = self.lut.compute_discrete_cost(individual=ind, args=self.args)
        if self.max_flops <= 0 or flops <= self.max_flops:
            return ind

        # Repair step 1: if transformer connections are ON, downgrade config or turn off connection
        for conn_idx in range(len(ind.trans_conns)):
            if ind.trans_conns[conn_idx] == 1:
                # First try downgrading config to cfg0 (d_model=32)
                if ind.trans_configs[conn_idx] > 0:
                    ind.trans_configs[conn_idx] = 0
                    flops, _ = self.lut.compute_discrete_cost(individual=ind, args=self.args)
                    if flops <= self.max_flops:
                        return ind
                # If still too high, turn off connection
                ind.trans_conns[conn_idx] = 0
                flops, _ = self.lut.compute_discrete_cost(individual=ind, args=self.args)
                if flops <= self.max_flops:
                    return ind

        # Repair step 2: if still > max_flops, replace heavy convs with lighter ops
        for op_list in [ind.normal_ops, ind.down_ops, ind.up_ops]:
            for i in range(len(op_list)):
                if flops <= self.max_flops:
                    return ind
                if op_list is ind.normal_ops and op_list[i] in (3, 5, 7):
                    op_list[i] = random.choice([1, 4, 6])  # identity, dep_conv, mbconv
                    flops, _ = self.lut.compute_discrete_cost(individual=ind, args=self.args)
                elif op_list is ind.down_ops and op_list[i] in (1, 2, 4):
                    op_list[i] = random.choice([0, 3, 5])  # max_pool, down_dep_conv, down_mbconv
                    flops, _ = self.lut.compute_discrete_cost(individual=ind, args=self.args)
                elif op_list is ind.up_ops and op_list[i] in (0, 2, 3):
                    op_list[i] = random.choice([1, 4])     # up_dep_conv, up_mbconv
                    flops, _ = self.lut.compute_discrete_cost(individual=ind, args=self.args)

        return ind

    def _eval(self, ind: ArchitectureIndividual) -> ArchitectureIndividual:
        sig = ind.gene_signature()
        if sig in self.eval_cache:
            cached = self.eval_cache[sig]
            ind.val_dice = cached.val_dice
            ind.val_jaccard = cached.val_jaccard
            ind.val_loss = cached.val_loss
            ind.val_accuracy = cached.val_accuracy
            ind.flops_g = cached.flops_g
            ind.params_m = cached.params_m
            ind.vram_mb = getattr(cached, 'vram_mb', 0.0)
            ind.objectives = cached.objectives
            return ind

        evaluated = evaluate_individual(
            individual=ind,
            model=self.model,
            train_queue=self.train_queue,
            val_queue=self.val_queue,
            lut=self.lut,
            criterion=self.criterion,
            args=self.args,
            num_bn_batches=self.num_bn_batches,
            max_val_batches=self.max_val_batches,
        )
        self.eval_cache[sig] = evaluated.clone()
        return evaluated

    def search(self) -> List[ArchitectureIndividual]:
        """
        Execute full NSGA-II search loop and return Rank-0 Pareto front.
        """
        start_time = time.time()
        log = self.logger.info if self.logger else print

        log("=" * 80)
        log("STAGE 2: FLOPs-AWARE NSGA-II ARCHITECTURE SEARCH")
        log("=" * 80)
        log(f"  Population Size (P): {self.pop_size}")
        log(f"  Generations (G)    : {self.generations}")
        log(f"  Max FLOPs Budget   : {self.max_flops:.2f} GMac")
        log(f"  Disable Conn0 Trans: {self.disable_conn0_trans} (resolution 128x128 skip is pure CNN)")
        log(f"  Crossover Prob (pc): {self.pc}")
        log(f"  Mutation Prob (pm) : {self.pm} (per-gene rate: {self.p_gene})")
        log(f"  BN Calib Batches   : {self.num_bn_batches}")
        log(f"  Val Batches/Eval   : {'All' if not self.max_val_batches else self.max_val_batches}")
        log("=" * 80 + "\n")

        # 1. Initialize Population
        log("[NSGA-II] Initializing population...")
        population: List[ArchitectureIndividual] = []
        for i in range(self.pop_size):
            ind = self.search_space.sample_individual()
            ind = self._enforce_constraints(ind)
            population.append(ind)

        # 2. Evaluate Initial Population
        log(f"[NSGA-II] Evaluating generation 0 ({self.pop_size} individuals with BN calibration)...")
        for idx, ind in enumerate(population):
            self._eval(ind)
            if (idx + 1) % max(1, self.pop_size // 4) == 0:
                log(f"  Evaluated {idx + 1}/{self.pop_size} | Last Dice: {ind.val_dice:.4f}, FLOPs: {ind.flops_g:.2f}G, VRAM: {ind.vram_mb:.1f}MB")

        # Initial ranking
        fronts = fast_non_dominated_sort(population)
        for front in fronts:
            compute_crowding_distance(front)

        prev_pareto_sigs = set()
        stagnation_count = 0

        # 3. Generational Loop
        for gen in range(1, self.generations + 1):
            gen_start = time.time()
            log(f"\n--- Generation {gen}/{self.generations} ---")

            # Create offspring via Crowded Tournament Selection, Crossover, and Mutation
            offspring: List[ArchitectureIndividual] = []
            for _ in range(self.pop_size):
                p1 = crowded_tournament_select(population)
                p2 = crowded_tournament_select(population)
                child = uniform_crossover(p1, p2, pc=self.pc, disable_conn0_trans=self.disable_conn0_trans)
                child = pointwise_mutate(child, self.search_space, pm=self.pm, p_gene=self.p_gene)
                child = self._enforce_constraints(child)
                self._eval(child)
                offspring.append(child)

            # Combine parents and offspring (size 2P). Drop duplicate genotypes: identical
            # individuals never dominate each other, so they would otherwise fill the
            # first front with copies and kill diversity.
            combined: List[ArchitectureIndividual] = []
            seen_sigs = set()
            for ind in population + offspring:
                sig = ind.gene_signature()
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    combined.append(ind)
            fronts = fast_non_dominated_sort(combined)

            # Select top P individuals for next generation based on Fronts & Crowding Distance
            new_population: List[ArchitectureIndividual] = []
            for front in fronts:
                compute_crowding_distance(front)
                if len(new_population) + len(front) <= self.pop_size:
                    new_population.extend(front)
                else:
                    # Sort remaining front by crowding distance descending and fill population
                    front.sort(key=lambda ind: ind.crowding_distance, reverse=True)
                    slots_left = self.pop_size - len(new_population)
                    new_population.extend(front[:slots_left])
                    break

            population = new_population

            # Re-rank the surviving population (ranks AND crowding must be consistent
            # for the next generation's tournament selection)
            fronts = fast_non_dominated_sort(population)
            for front in fronts:
                compute_crowding_distance(front)
            rank0_front = fronts[0] if len(fronts) > 0 else []

            # Statistics
            best_dice = max(ind.val_dice for ind in rank0_front) if rank0_front else 0.0
            min_flops = min(ind.flops_g for ind in rank0_front) if rank0_front else 0.0
            front_max_flops = max(ind.flops_g for ind in rank0_front) if rank0_front else 0.0
            elapsed = time.time() - gen_start

            log(f"Gen {gen:2d} finished in {elapsed:.1f}s | Pareto Front (Rank 0) size: {len(rank0_front)}")
            log(f"  Best Val Dice: {best_dice:.4f} | FLOPs range: [{min_flops:.2f}G .. {front_max_flops:.2f}G]")

            # Stagnation check
            curr_sigs = {ind.gene_signature() for ind in rank0_front}
            if curr_sigs == prev_pareto_sigs:
                stagnation_count += 1
                if stagnation_count >= self.stagnation_limit:
                    log(f"[NSGA-II] Early stopping triggered: Pareto front unchanged for {stagnation_count} generations.")
                    break
            else:
                stagnation_count = 0
                prev_pareto_sigs = curr_sigs

        total_time = time.time() - start_time
        log(f"\n[NSGA-II] Architecture search completed in {total_time/60:.2f} minutes.")

        # Final non-dominated sort
        final_fronts = fast_non_dominated_sort(population)
        pareto_front = final_fronts[0]
        compute_crowding_distance(pareto_front)
        
        # Sort Pareto front by FLOPs ascending for clean presentation
        pareto_front.sort(key=lambda ind: ind.flops_g)
        return pareto_front


def select_pareto_representative_models(pareto_front: List[ArchitectureIndividual]) -> Dict[str, ArchitectureIndividual]:
    """
    Selects 3 key representative models from the Pareto Front:
    1. 'best_dice': Highest accuracy / segmentation quality.
    2. 'best_efficiency': Lowest FLOPs footprint.
    3. 'knee_point': Best balanced trade-off (minimum Euclidean distance to ideal point).
    """
    if not pareto_front:
        return {}

    best_dice = max(pareto_front, key=lambda ind: ind.val_dice)
    best_efficiency = min(pareto_front, key=lambda ind: ind.flops_g)

    # Knee point calculation (min L2 distance to normalized ideal point (0, 0, 0))
    dices = [ind.val_dice for ind in pareto_front]
    flops = [ind.flops_g for ind in pareto_front]
    params = [ind.params_m for ind in pareto_front]

    min_d, max_d = min(dices), max(dices)
    min_f, max_f = min(flops), max(flops)
    min_p, max_p = min(params), max(params)

    range_d = max_d - min_d if max_d > min_d else 1.0
    range_f = max_f - min_f if max_f > min_f else 1.0
    range_p = max_p - min_p if max_p > min_p else 1.0

    knee_ind = None
    min_dist = float('inf')

    for ind in pareto_front:
        norm_error = (max_d - ind.val_dice) / range_d
        norm_flops = (ind.flops_g - min_f) / range_f
        norm_params = (ind.params_m - min_p) / range_p

        dist = math.sqrt(norm_error ** 2 + norm_flops ** 2 + norm_params ** 2)
        if dist < min_dist:
            min_dist = dist
            knee_ind = ind

    return {
        'best_dice': best_dice,
        'best_efficiency': best_efficiency,
        'knee_point': knee_ind if knee_ind else best_dice,
    }


def export_pareto_front_reports(pareto_front: List[ArchitectureIndividual],
                                model: nn.Module,
                                save_dir: str,
                                args,
                                logger=None):
    """
    Exports comprehensive reports for discovered Pareto-optimal architectures:
    1. pareto_front.json: Full structured metadata for all Pareto front models.
    2. pareto_front_genotypes.txt: Formatted Python Genotype definitions ready for genotypes.py.
    3. Console table summarizing the Pareto Front.
    """
    log = logger.info if logger else print
    os.makedirs(save_dir, exist_ok=True)

    representatives = select_pareto_representative_models(pareto_front)
    timestamp = time.strftime('%Y%m%d_%H%M%S')

    # 1. Print formatted Pareto summary table
    log("\n" + "=" * 105)
    log("DISCOVERED PARETO FRONT ARCHITECTURES (Rank-0 Non-Dominated Solutions)")
    log("=" * 105)
    log(f"{'ID':<4} | {'Val Dice':<9} | {'Val Jaccard':<11} | {'FLOPs (G)':<10} | {'Params (M)':<11} | {'Peak VRAM':<10} | {'Active Trans':<13} | {'Tag':<15}")
    log("-" * 105)

    json_payload = []
    for idx, ind in enumerate(pareto_front):
        tag = ""
        if ind == representatives.get('knee_point'):
            tag = "★ KNEE POINT"
        elif ind == representatives.get('best_dice'):
            tag = "▲ BEST DICE"
        elif ind == representatives.get('best_efficiency'):
            tag = "▼ BEST EFFICIENCY"

        active_trans = sum(1 for c in ind.trans_conns if c == 1)
        log(f"{idx:<4} | {ind.val_dice*100:6.2f}%   | {ind.val_jaccard*100:6.2f}%     | {ind.flops_g:8.3f} G | {ind.params_m:8.3f} M  | {ind.vram_mb:6.1f} MB  | {active_trans:<2} active     | {tag:<15}")

        json_payload.append({
            'id': idx,
            'tag': tag,
            **ind.to_dict()
        })
    log("=" * 105 + "\n")

    # 2. Save JSON file
    json_path = os.path.join(save_dir, 'pareto_front.json')
    with open(json_path, 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'dataset': getattr(args, 'dataset', 'unknown'),
            'pareto_solutions_count': len(pareto_front),
            'solutions': json_payload
        }, f, indent=2)
    log(f"Saved Pareto Front metadata to: {json_path}")

    # 3. Export Genotypes text file
    genotype_txt_path = os.path.join(save_dir, 'pareto_front_genotypes.txt')
    with open(genotype_txt_path, 'w') as f:
        f.write(f"# Discovered Pareto Front Genotypes - {timestamp}\n")
        f.write(f"# Total non-dominated architectures: {len(pareto_front)}\n\n")

        for key, ind in representatives.items():
            apply_individual_to_model(ind, model)
            model_inner = model.module if hasattr(model, 'module') else model
            geno = model_inner.genotype()

            geno_name = f"cwin_{key}_{timestamp}"
            f.write(f"# {'='*70}\n")
            f.write(f"# {key.upper()} (Dice: {ind.val_dice*100:.2f}%, FLOPs: {ind.flops_g:.3f}G, Params: {ind.params_m:.3f}M)\n")
            f.write(f"# {'='*70}\n")
            f.write(f"{geno_name} = Genotype(\n")
            f.write(f"    normal_down={geno.normal_down},\n")
            f.write(f"    normal_down_concat={geno.normal_down_concat},\n")
            f.write(f"    normal_up={geno.normal_up},\n")
            f.write(f"    normal_up_concat={geno.normal_up_concat},\n")
            f.write(f"    normal_normal={geno.normal_normal},\n")
            f.write(f"    normal_normal_concat={geno.normal_normal_concat},\n")
            f.write(f"    transformer_connections={geno.transformer_connections},\n")
            f.write(f"    transformer_configs={geno.transformer_configs},\n")
            f.write(f"    transformer_type='{getattr(args, 'transformer_type', 'swin')}',\n")
            f.write(f"    window_size={getattr(args, 'window_size', 7)},\n")
            f.write(f"    num_encoder_layers={getattr(args, 'num_encoder_layers', 6)}\n")
            f.write(")\n\n")

    log(f"Saved Genotypes code to: {genotype_txt_path}")
