"""`train.lean_quantizer`: upstream's quantizer training forward without the dense one-hot matrices.

Upstream `MultiscaleResidualVectorQuantizer.forward` builds, per level and per forward, a float32
one-hot matrix of [windows x level length, codebook size] and takes the codebook EMA statistics from
it: `encodings.sum(0)` (how often each code was chosen) and `encodings.t() @ flat_input` (the sum of
the inputs that chose it). It also keeps every level's distance matrix (same size) and the one-hot
alive until the next level has built its own, and builds the distance matrix out of three temporaries
of that size. At TinyStories size that is several 2 MB-per-window matrices at once.

`lean_forward` is a reimplementation of that method, used as an instance-level override of the built
quantizer (`use_lean_quantizer`); upstream's code is not touched. What changes:

- the counts are an `index_add_` of ones (exact: whole numbers below 2^24 in float32, in any order),
  the sums an `index_add_` of the inputs (the same sums as the matmul, added in another order, so they
  match to float rounding, not bit for bit). On CUDA `index_add_` adds with atomics, in an order that
  changes from run to run: two lean runs with the same seed, or a resumed run and an uninterrupted one,
  can differ in the last bits and drift apart. Bitwise reproducibility (of resume too) is not
  guaranteed with `train.lean_quantizer` on CUDA;
- the nearest code is found from one [N, V] buffer instead of three and the buffer is freed at once
  (`nearest_codes`); the distances are the same numbers as upstream's, see there;
- the distances are computed without autograd (the argmin has no gradient, so the gradients do not
  change).

Everything else is upstream's, in upstream's order, including every draw from torch's random number
generator (nested dropout, its level, dead-code restarts), so a seeded run draws the same numbers: the
per-level EMA decay (with our accumulation correction, which `apply_ema_accumulation` writes into the
quantizer before training), epsilon smoothing, dead-code restart, `codebook_hit`, the straight-through
estimator at level 0 with learned sampling, `quant_resi`, the VQ loss, fine-level (nested) dropout and its
annealing counter, and the returned tuple. The inference methods (`z_to_idx`, `encode`, ...) are not
overridden.

Only with the quantizer in FP32 (`train.quantizer_fp32: true`; the config refuses the other
combination): under autocast upstream's EMA matmul rounds the sums to FP16/BF16, which the FP32
`index_add_` does not, so the codebooks would drift from upstream's.

Host synchronisations and `torch.compile`. Upstream's forward reads each level's codebook utilization
with `.item()` (a host synchronisation per level), marks `codebook_hit` with `index_put_` of a Python 1 (a
host-to-device copy per level on CUDA), and picks each level's `quant_resi` module with numpy, which dynamo
cannot trace: a graph break inside the level loop, after which dynamo runs the whole loop eagerly. The lean
forward returns the utilization as float64 tensors with upstream's values (`codebook_utilization`; on MPS,
which has no float64, computed on the host from one read of the counts), marks
the hits with `index_fill_`, picks the `quant_resi` modules once (`_quant_resi_modules`), and draws
nested dropout's two random numbers in small functions outside the compiled graph
(`_nested_dropout_draw`, `_nested_dropout_prefix`): the same draws from the same CPU generator in the same
order as eagerly. A compiled model then compiles the level loop. Left as upstream has them: the annealed
nested-dropout probability (one `.item()` per forward, only with `fine_drop.prob_start`) and dead-code
restarts (one `.item()` per level, and a graph break in the loop, only with `restart_threshold` > 0).

`train.fast_code_search` (`fast_nearest_codes`): the nearest code from an FP16 shortlist, certified by an
error bound, the FP32 path's distances for the rows the bound cannot settle; see there and
`fast_search_bounds`.

The structure of `lean_forward` follows upstream's `forward` (HazyResearch/ncm, models/quant.py, MIT
licence: see licenses/ncm-MIT.txt).
"""

from __future__ import annotations

import contextlib
import math
import types
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn import functional as F

# Elements of the [rows, codebook size] temporary that adds the squared norms into the distance buffer
# (64 MB in float32): few kernel launches per level, small next to the buffer at training batches.
DISTANCE_CHUNK_ELEMENTS = 1 << 24


@torch.no_grad()
def lean_distances(flat_input: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Upstream's `_distances(flat_input, codebook)` in one [N, V] buffer.

    Upstream computes `(|x|^2 + |e|^2) - 2 * (x @ e.T)` with three [N, V] temporaries. Here the
    product is computed by the same matmul call into one buffer, multiplied by -2 in place, and
    `(|x|^2 + |e|^2)` is added to it a block of rows at a time (all at once inside `torch.compile`,
    which fuses the sum into the addition without a temporary). Per element that is
    `(a + b) + (-2m)`, which IEEE arithmetic rounds exactly like upstream's `(a + b) - 2m`
    (multiplying by -2 is exact, `x - y` is `x + (-y)`, and addition is commutative), and elementwise
    work done by rows gives the same numbers as done at once. So, in FP32 (the only combination the
    config allows, see the module docstring), the distances are bit for bit upstream's whenever the
    matmul is (the same call on the same tensors), and so are the codes;
    tests/test_lean_quant.py checks that against upstream's `_distances`. Without autograd: the codes
    are an argmin, which has no gradient.
    """
    squared_inputs = torch.sum(flat_input**2, dim=1, keepdim=True)
    squared_codes = torch.sum(codebook**2, dim=1)
    distances = torch.matmul(flat_input, codebook.t())
    result_type = torch.promote_types(torch.promote_types(squared_inputs.dtype, squared_codes.dtype),
                                      distances.dtype)
    if distances.dtype != result_type:  # autocast: a low-precision product, float32 norms
        distances = distances.to(result_type)
    distances.mul_(-2)
    if torch.compiler.is_compiling():
        return distances.add_(squared_inputs + squared_codes)
    rows_per_chunk = max(1, DISTANCE_CHUNK_ELEMENTS // max(1, distances.shape[1]))
    for start in range(0, distances.shape[0], rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        distances[rows].add_(squared_inputs[rows] + squared_codes)
    return distances


def nearest_codes(flat_input: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """The code upstream's forward picks for each row: the argmin over the distances. The distance
    buffer is freed on return, not kept until the next level as in upstream's forward."""
    return torch.argmin(lean_distances(flat_input, codebook), dim=1)


# --- train.fast_code_search ------------------------------------------------------------------------
#
# The nearest code from a low-precision distance pass, certified by an error bound; see `fast_nearest_codes`.

FAST_SEARCH_CANDIDATES = 8  # codes per row whose FP32 distances are computed after the low-precision pass
FAST_SEARCH_SPARE_SHARE = 32  # up to 1/32 of a level's rows (at least FAST_SEARCH_MIN_SPARE) may need the
FAST_SEARCH_MIN_SPARE = 16  # full FP32 distances; with more the whole level takes the FP32 path
_FP32_UNIT = 2.0 ** -24  # unit roundoff of float32 (round to nearest)
_FP32_SPACING = 2.0 ** -23  # one unit in the last place: what a truncating adder can lose per addition
_TF32_UNIT = 2.0 ** -11
_SLACK = 1.0 + 2.0 ** -10  # on norms computed in FP32 (their relative error is below 400 x 2^-24 here)


@dataclass(frozen=True)
class FastSearch:
    """Settings of `fast_nearest_codes`.

    dtype        the low-precision type of the shortlist pass (float16: tensor cores at twice the FP32 rate on
                 an RTX 40xx, 11 significant bits; bfloat16 has 8)
    candidates   codes per row whose FP32 distances decide
    tf32_matmul  whether the FP32 path's matmuls may run in TF32 (`torch.backends.cuda.matmul.allow_tf32`); the
                 error bound of that path is widened accordingly
    native       None: the low-precision matmul runs in `dtype` on CUDA (tensor cores, FP32 sums: see
                 `shortlist_scores`) and is simulated elsewhere (inputs rounded to `dtype`, products summed in
                 FP32, the result rounded to `dtype`: what the tensor cores do); True or False forces one or
                 the other
    """

    dtype: torch.dtype = torch.float16
    candidates: int = FAST_SEARCH_CANDIDATES
    tf32_matmul: bool = False
    native: bool | None = None

    def __post_init__(self):
        if self.dtype not in _REDUCTION_FLAGS:
            known = ", ".join(str(dtype).replace("torch.", "") for dtype in _REDUCTION_FLAGS)
            raise ValueError(f"FastSearch dtype must be one of {known} (the low-precision types whose cuBLAS sums "
                             f"`_exact_sum_flags` keeps in FP32), got {self.dtype}")
        if self.candidates < 1:
            raise ValueError(f"FastSearch candidates must be at least 1, got {self.candidates}")


def fp32_matmul_may_use_tf32() -> bool:
    """Whether CUDA FP32 matmuls may run in TF32 now (`torch.set_float32_matmul_precision`, `allow_tf32`)."""
    return bool(torch.backends.cuda.matmul.allow_tf32)


# cuBLAS settings of PyTorch that would let a FP16 (BF16) matmul sum in the low type: the reduced-precision
# reduction (split-K partial sums reduced in the output type; allowed by default) and FP16 accumulation (off by
# default). The bound of `fast_search_bounds` assumes FP32 sums, so the shortlist matmul switches both off
# while it runs and puts them back at once (`_exact_sum_flags`); nothing else sees them changed.
_REDUCTION_FLAGS = {
    torch.float16: ("_get_cublas_allow_fp16_reduced_precision_reduction",
                    "_set_cublas_allow_fp16_reduced_precision_reduction"),
    torch.bfloat16: ("_get_cublas_allow_bf16_reduced_precision_reduction",
                     "_set_cublas_allow_bf16_reduced_precision_reduction"),
}


def _reduction_state(getter: str):
    """The full reduced-precision-reduction state of cuBLAS: a bool in older torch, (allowed, split-K
    allowed) since the split-K setting was added."""
    return getattr(torch._C, getter)()


def _set_reduction_state(setter: str, state) -> None:
    """Set the state as `_reduction_state` returned it: one argument for a bool, two for the tuple form (the
    setter of a torch with the tuple form takes both)."""
    if isinstance(state, tuple):
        getattr(torch._C, setter)(*state)
    else:
        getattr(torch._C, setter)(state)


def _without_reduction(state):
    """`state` with the reduced-precision reduction off and everything else (the split-K setting) kept."""
    return (False, *state[1:]) if isinstance(state, tuple) else False


@contextlib.contextmanager
def _exact_sum_flags(dtype: torch.dtype):
    """cuBLAS sums `dtype` products in FP32 throughout inside the block; every setting is put back exactly as
    it was, in the form this torch keeps it (`_reduction_state`). FP16 accumulation, a setting of newer torch,
    is switched off where it exists. cuBLAS reads these settings on the host when the matmul is launched, so
    restoring right after the call is safe."""
    getter, setter = _REDUCTION_FLAGS[dtype]
    reduction = _reduction_state(getter)
    accumulation = torch._C._get_cublas_allow_fp16_accumulation() \
        if hasattr(torch._C, "_get_cublas_allow_fp16_accumulation") else None
    try:
        _set_reduction_state(setter, _without_reduction(reduction))
        if accumulation is not None:
            torch._C._set_cublas_allow_fp16_accumulation(False)
        yield
    finally:
        _set_reduction_state(setter, reduction)
        if accumulation is not None:
            torch._C._set_cublas_allow_fp16_accumulation(accumulation)


def _scores_matmul(augmented: torch.Tensor, augmented_codes: torch.Tensor) -> torch.Tensor:
    return torch.matmul(augmented, augmented_codes.t())


@torch.library.custom_op("ncm_train::shortlist_scores", mutates_args=())
def shortlist_scores(augmented: torch.Tensor, augmented_codes: torch.Tensor, native: bool) -> torch.Tensor:
    """The shortlist matmul `augmented @ augmented_codes.T` in their low type, with FP32 sums.

    native: in the low type on the device (tensor cores on CUDA), with cuBLAS's reduced-precision reductions
    and FP16 accumulation switched off for this call only (`_exact_sum_flags`). Otherwise simulated: the
    products of the rounded inputs (11 x 11 or 8 x 8 significant bits fit in FP32) summed in an FP32 matmul,
    the result rounded to the low type (what the tensor cores do).

    A custom operator, so that `torch.compile` does not trace into it: dynamo and inductor call it as it is
    at run time, every call (an opaque extern kernel), so the settings are switched around the very matmul,
    compiled as eagerly, and the compiled graph does not break."""
    if not native:
        return torch.matmul(augmented.float(), augmented_codes.float().t()).to(augmented.dtype)
    with _exact_sum_flags(augmented.dtype):
        return _scores_matmul(augmented, augmented_codes)


@shortlist_scores.register_fake
def _(augmented, augmented_codes, native):
    return augmented.new_empty((augmented.shape[0], augmented_codes.shape[0]))


def fp32_path_error(squared_inputs: torch.Tensor, squared_codes: torch.Tensor, dim: int,
                    options: FastSearch) -> torch.Tensor:
    """E_D: how far the FP32 path's distance `fl(fl(a + b) + fl(-2 fl(x.e)))` of a code can be from the exact
    value a + b - 2 x.e of its formula (a = |x|^2 and b = |e|^2 as that path computes them; the arguments
    broadcast: rows against codes). With nx >= |x|, ne >= |e|, u = 2^-24 and the matmul's error at most
    E_mm = 2 C 2^-23 nx ne (four times the classical bound, so that adders which truncate are covered; with TF32
    matmuls (2^-10 + 2^-22 + 2 C 2^-23) nx ne):
        E_D = 2.02 (E_mm + u (a + b + nx ne)).
    Two codes whose exact distances differ by less than the sum of their E_D are a tie to FP32 rounding."""
    nx = torch.sqrt(squared_inputs) * _SLACK
    ne = torch.sqrt(squared_codes) * _SLACK
    return 2.02 * (_matmul_unit(dim, options) * nx * ne + _FP32_UNIT * (squared_inputs + squared_codes + nx * ne))


def _matmul_unit(dim: int, options: FastSearch) -> float:
    if options.tf32_matmul:
        return 2 * _TF32_UNIT + _TF32_UNIT**2 + 2 * dim * _FP32_SPACING
    return 2 * dim * _FP32_SPACING


@dataclass(frozen=True)
class FastSearchBounds:
    """The per-row numbers of the certified shortlist (see `fast_search_bounds`): the two coefficients of the
    augmented row, and the error terms of the bound F = alpha n + beta b + gamma."""

    norm_weight: torch.Tensor  # c_n, per row
    alpha: torch.Tensor  # per row
    gamma: torch.Tensor  # per row
    squared_weight: float  # c_b
    beta: float


def fast_search_bounds(squared_inputs: torch.Tensor, largest_squared_code: torch.Tensor, dim: int, width: int,
                       options: FastSearch) -> FastSearchBounds:
    """The error bound of the low-precision pass, folded into it.

    Notation (one row x against code e_j): a = |x|^2 and b_j = |e_j|^2 as the FP32 path computes them,
    n_j = sqrt(b_j)(1 + 2^-10) >= |e_j|, nx = sqrt(a)(1 + 2^-10) >= |x|, m_j = x.e_j exactly, u = 2^-24; for the
    low type ul its unit roundoff (2^-11 for FP16, 2^-8 for BF16) and tau half its smallest subnormal step;
    K = `width` terms per dot product.

    The low-precision pass computes, for each code, one dot product of the augmented row r = [x, c_b, c_n]
    with the augmented code v_j = [e_j, b_j, n_j] (zeros pad both to `width`): H_j = m_j + c_b b_j + c_n n_j,
    inputs rounded to the low type, products summed in FP32, the result rounded to the low type (what tensor
    cores do). Its error is at most
        E_H = kappa sum|r v| + taus,   sum|r v| <= nx n_j + |c_b| b_j + c_n n_j,
        kappa = 1.01 ((2 ul + ul^2) + 2 K 2^-23 (1 + ul)^2 + ul (1 + ul)^2 (1 + 2 K 2^-23))
    (input rounding; the FP32 summation, at four times the classical bound so that truncating adders are
    covered; output rounding), taus = tm tau (sum|r| + sum|v|) + tm K tau^2 + 1.01 tau with
    tm = 1.01 (1 + ul)^2 (1 + 2 K 2^-23), sum|r| <= sqrt(C) nx + |c_b| + c_n, sum|v| <= (sqrt(C) + 1) n_j + b_j.

    The FP32 path's distance D_j then lies within F_j = 2 E_H + E_D (`fp32_path_error`) of
    a + b_j (1 + 2 c_b) + 2 c_n n_j - 2 H~_j. F_j is affine in n_j and b_j:
        F_j <= alpha n_j + beta b_j + gamma,
        alpha = 2 kappa (nx + c_n) + delta nx + 2 tm tau (sqrt(C) + 1),   delta = 2.02 (E_mm unit + u),
        beta  = 2 kappa |c_b| + 2.02 u + 2 tm tau,
        gamma = 2.02 u a + 2 (tm tau (sqrt(C) nx + |c_b| + c_n) + tm K tau^2 + 1.01 tau) + 16 u (nx N + B + a)
    (N >= max n_j and B >= max b_j; the last term covers the FP32 rounding of evaluating these bounds).
    The coefficients are chosen so that the lower bound needs no per-code term: c_b = -(1 - beta) / 2 and
    c_n = alpha / 2, that is beta = (kappa + 2.02 u + 2 tm tau) / (1 + kappa) and
    c_n = (kappa nx + delta nx / 2 + tm tau (sqrt(C) + 1)) / (1 - kappa). Then for every code
        a - 2 H~_j - gamma  <=  D_j  <=  a - 2 H~_j + 2 beta b_j + 2 alpha n_j + gamma,
    so ranking by H~ is ranking by the lower bound. `_candidate_codes` uses that."""
    info = torch.finfo(options.dtype)
    ul, tau = info.eps / 2, info.tiny * info.eps / 2
    sum_unit = 2 * width * _FP32_SPACING
    kappa = 1.01 * ((2 * ul + ul * ul) + sum_unit * (1 + ul) ** 2 + ul * (1 + ul) ** 2 * (1 + sum_unit))
    tm = 1.01 * (1 + ul) ** 2 * (1 + sum_unit)
    root = math.sqrt(dim)
    delta = 2.02 * (_matmul_unit(dim, options) + _FP32_UNIT)
    beta = (kappa + 2.02 * _FP32_UNIT + 2 * tm * tau) / (1 + kappa)
    squared_weight = -(1 - beta) / 2
    nx = torch.sqrt(squared_inputs) * _SLACK
    norm_weight = (kappa * nx + delta * nx / 2 + tm * tau * (root + 1)) / (1 - kappa)
    largest_norm = torch.sqrt(largest_squared_code) * _SLACK
    gamma = (2.02 * _FP32_UNIT * squared_inputs
             + 2 * (tm * tau * (root * nx + abs(squared_weight) + norm_weight) + tm * width * tau * tau + 1.01 * tau)
             + 16 * _FP32_UNIT * (nx * largest_norm + largest_squared_code * _SLACK + squared_inputs))
    return FastSearchBounds(norm_weight=norm_weight, alpha=2 * norm_weight, gamma=gamma,
                            squared_weight=squared_weight, beta=beta)


def fast_search_in_range(squared_inputs: torch.Tensor, largest_squared_code: torch.Tensor,
                         bounds: FastSearchBounds, options: FastSearch) -> torch.Tensor:
    """A 0-dim bool tensor: no augmented input and no low-precision dot product can overflow the low type
    (with a factor 4 to spare), and nothing is NaN. False sends the level to the FP32 path."""
    info = torch.finfo(options.dtype)
    nx = torch.sqrt(squared_inputs.max()) * _SLACK
    largest_norm = torch.sqrt(largest_squared_code) * _SLACK
    weight = bounds.norm_weight.max()
    largest = (nx + 1) * (largest_norm + 1) + largest_squared_code * _SLACK + (weight + 1) * (largest_norm + 1)
    return largest < info.max / 4  # False for NaN and infinity too


def _low_precision_scores(rows: torch.Tensor, norm_weights: torch.Tensor, augmented_codes: torch.Tensor,
                          bounds: FastSearchBounds, options: FastSearch) -> torch.Tensor:
    """H~ = [rows, c_b, c_n] . [codes, |codes|^2, norms] in the low type (see `fast_search_bounds`)."""
    pad = augmented_codes.shape[1] - rows.shape[1] - 2
    augmented = torch.cat([rows, rows.new_full((rows.shape[0], 1), bounds.squared_weight), norm_weights[:, None],
                           rows.new_zeros((rows.shape[0], pad))], dim=1).to(options.dtype)
    native = rows.device.type == "cuda" if options.native is None else options.native
    return shortlist_scores(augmented, augmented_codes, native)


def _candidate_codes(rows: torch.Tensor, squared_rows: torch.Tensor, codebook: torch.Tensor,
                     squared_codes: torch.Tensor, code_norms: torch.Tensor, augmented_codes: torch.Tensor,
                     bounds: FastSearchBounds, block: slice, options: FastSearch) -> tuple[torch.Tensor, torch.Tensor]:
    """For a block of rows: the code with the smallest FP32 distance among the `candidates` codes of the
    highest H~ (lowest lower bound), and whether the row is uncertain: the next code's lower bound is not
    above the smallest upper bound of the candidates, so the FP32 path's argmin may lie outside them."""
    k = options.candidates
    alpha, gamma = bounds.alpha[block], bounds.gamma[block]
    scores = _low_precision_scores(rows, bounds.norm_weight[block], augmented_codes, bounds, options)
    top, picked = torch.topk(scores, k + 1, dim=1, largest=True, sorted=True)
    del scores
    top = top.float()
    shortlist = picked[:, :k]
    lower_next = -2 * top[:, k] - gamma
    upper = -2 * top[:, :k] + 2 * bounds.beta * squared_codes[shortlist] + 2 * alpha[:, None] * code_norms[shortlist]
    upper = upper + gamma[:, None]
    uncertain = ~(lower_next > upper.min(dim=1).values)  # NaN anywhere: uncertain
    # ascending code index, so that of equal FP32 distances the first code wins, as in argmin over all codes
    candidates, _ = torch.sort(shortlist, dim=1)
    if torch.compiler.is_compiling():  # inductor gathers, multiplies and sums in one kernel
        products = (codebook[candidates] * rows[:, None, :]).sum(-1)
    else:
        products = torch.bmm(codebook[candidates], rows[:, :, None]).squeeze(2)
    # the FP32 path's formula: (|x|^2 + |e|^2) + (-2 x.e)
    distances = (squared_rows[:, None] + squared_codes[candidates]) + products * -2
    chosen = candidates.gather(1, torch.argmin(distances, dim=1, keepdim=True)).squeeze(1)
    return chosen, uncertain


def fast_search_pass(flat_input: torch.Tensor, codebook: torch.Tensor,
                     options: FastSearch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The shortlist pass of `fast_nearest_codes` over all rows: (codes, uncertain rows, in range)."""
    dim = flat_input.shape[1]
    squared_inputs = torch.sum(flat_input**2, dim=1)  # as `lean_distances` computes |x|^2 and |e|^2
    squared_codes = torch.sum(codebook**2, dim=1)
    code_norms = torch.sqrt(squared_codes) * _SLACK
    largest = squared_codes.max()
    width = -(-(dim + 2) // 8) * 8  # a multiple of 8 for the tensor cores; the padding is zeros
    bounds = fast_search_bounds(squared_inputs, largest, dim, width, options)
    in_range = fast_search_in_range(squared_inputs, largest, bounds, options)
    augmented_codes = torch.cat([codebook, squared_codes[:, None], code_norms[:, None],
                                 codebook.new_zeros((codebook.shape[0], width - dim - 2))], dim=1).to(options.dtype)
    rows_per_block = max(1, DISTANCE_CHUNK_ELEMENTS // max(1, codebook.shape[0]))
    codes, uncertain = [], []
    for start in range(0, flat_input.shape[0], rows_per_block):
        block = slice(start, start + rows_per_block)
        chosen, unsure = _candidate_codes(flat_input[block], squared_inputs[block], codebook, squared_codes,
                                          code_norms, augmented_codes, bounds, block, options)
        codes.append(chosen)
        uncertain.append(unsure)
    return torch.cat(codes), torch.cat(uncertain), in_range


def fast_search_spare_rows(rows: int) -> int:
    """How many uncertain rows of a level get the full FP32 distances before the whole level does."""
    return min(rows, max(FAST_SEARCH_MIN_SPARE, -(-rows // FAST_SEARCH_SPARE_SHARE)))


def _all_rows_fp32(flat_input, codebook, codes, uncertain):
    return nearest_codes(flat_input, codebook)


def _uncertain_rows_fp32(flat_input, codebook, codes, uncertain):
    """The FP32 path's codes for the uncertain rows (there are at most `fast_search_spare_rows` of them),
    a fixed number of rows so that the shapes do not depend on the data (`torch.cond`)."""
    rows = torch.topk(uncertain.to(flat_input.dtype), fast_search_spare_rows(flat_input.shape[0])).indices
    exact = nearest_codes(flat_input[rows], codebook)
    return codes.index_copy(0, rows, torch.where(uncertain[rows], exact, codes[rows]))


@torch.no_grad()
def fast_nearest_codes(flat_input: torch.Tensor, codebook: torch.Tensor, options: FastSearch) -> torch.Tensor:
    """`nearest_codes` from a low-precision shortlist (`train.fast_code_search`).

    1. A score of every code from one low-precision matmul (FP16 tensor cores on CUDA), in blocks of rows:
       minus half a lower bound of its FP32 distance, the error bound folded into the matmul
       (`fast_search_bounds`).
    2. Per row the `candidates` (8) codes of the best scores; their FP32 distances, computed with the FP32
       path's formula, pick the code (of equal distances the lowest code index, as argmin over all codes does).
    3. A row is certain when the lower bound of the next code is above the smallest upper bound of the
       candidates: then no code outside the candidates can be the FP32 path's argmin. Uncertain rows get the
       FP32 path's own distances (`nearest_codes` on those rows); when more than `fast_search_spare_rows`
       rows of the level are uncertain, or a value could overflow the low type, the whole level takes the
       FP32 path.

    So a row gets the FP32 path's code, except where the FP32 distances of two codes lie within FP32
    rounding of each other (the candidates' FP32 dot products are summed in another order than the full
    matmul's, and so are the uncertain rows' in a matmul of another shape). One host synchronisation per
    level (whether the level needs the FP32 path); inside `torch.compile` that decision is a `torch.cond`, so
    the graph does not break. Memory: one [rows, codes] block of the low type at a time (32 MB at 4,096
    codes in FP16) instead of the FP32 path's [rows, codes] float32 buffer."""
    if codebook.shape[0] <= options.candidates + 1:  # nothing to shortlist
        return nearest_codes(flat_input, codebook)
    if torch.compiler.is_compiling():
        codes, uncertain, in_range = fast_search_pass(flat_input, codebook, options)
        full = (uncertain.sum() > fast_search_spare_rows(flat_input.shape[0])) | ~in_range
        return torch.cond(full, _all_rows_fp32, _uncertain_rows_fp32, (flat_input, codebook, codes, uncertain))
    return fast_search_decision(flat_input, codebook, options)[0]


@torch.no_grad()
def fast_search_decision(flat_input: torch.Tensor, codebook: torch.Tensor,
                         options: FastSearch) -> tuple[torch.Tensor, int, bool]:
    """`fast_nearest_codes` outside `torch.compile`, with its decision: (codes, uncertain rows, whether the whole
    level took the FP32 path). A codebook too small to shortlist (at most `candidates` + 1 codes) takes the FP32
    path for every row: 0 uncertain rows, a full level. Otherwise one host synchronisation (the count and the
    decision, read together)."""
    if codebook.shape[0] <= options.candidates + 1:  # nothing to shortlist
        return nearest_codes(flat_input, codebook), 0, True
    codes, uncertain, in_range = fast_search_pass(flat_input, codebook, options)
    full = (uncertain.sum() > fast_search_spare_rows(flat_input.shape[0])) | ~in_range
    count, full = (int(value) for value in torch.stack([uncertain.sum(), full.long()]).tolist())  # one sync
    if full:
        return _all_rows_fp32(flat_input, codebook, codes, uncertain), count, True
    if count == 0:
        return codes, 0, False
    rows = torch.nonzero(uncertain).squeeze(1)  # the same rows `_uncertain_rows_fp32` takes the FP32 path for
    return codes.index_copy(0, rows, nearest_codes(flat_input[rows], codebook)), count, False


@torch.no_grad()
def ema_statistics(indices: torch.Tensor, flat_input: torch.Tensor, codebook_size: int,
                   dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """How often each code was chosen and the sum of the inputs that chose it, in `dtype`: what
    upstream takes from its one-hot matrix as `encodings.sum(0)` and `encodings.t() @ flat_input`."""
    flat_indices = indices.reshape(-1)
    counts = torch.zeros(codebook_size, dtype=dtype, device=flat_input.device)
    counts.index_add_(0, flat_indices, torch.ones(flat_indices.shape[0], dtype=dtype, device=flat_input.device))
    sums = torch.zeros(codebook_size, flat_input.shape[1], dtype=dtype, device=flat_input.device)
    sums.index_add_(0, flat_indices, flat_input.detach().to(dtype))
    return counts, sums


@torch.compiler.disable
def _nested_dropout_draw(probability: float) -> bool:
    """Upstream's nested-dropout decision, `float(torch.rand(())) < probability`, drawn from torch's global CPU
    generator.

    Outside `torch.compile` (`disable`) so a compiled run draws exactly what an eager run draws, from the
    same generator in the same order. Traced into a graph, inductor would generate the number with its
    own generator, and `float()` of it is a graph break anyway. Returning the decision rather than the number
    lets dynamo compile the rest of the forward once per decision (it would specialise on the number)."""
    return float(torch.rand(())) < probability


@torch.compiler.disable
def _nested_dropout_prefix(z_hat_keep: list, kmin: int, kmax: int) -> torch.Tensor:
    """Upstream's choice of the coarse prefix that nested dropout decodes: `K = int(torch.randint(kmin,
    kmax + 1, ()))`, then `z_hat_keep[K]`. Outside `torch.compile` for the same reason as
    `_nested_dropout_draw`; picking the prefix here too keeps the compiled code free of a value of K
    (dynamo would compile the rest of the forward once per value)."""
    return z_hat_keep[int(torch.randint(kmin, kmax + 1, ()))]


def _quant_resi_modules(vq) -> tuple | None:
    """The `quant_resi` module each level uses, picked once: what upstream's `_apply_quant_resi` picks per
    call with `self.quant_resi[level / max(levels - 1, 1)]`. Upstream's container picks it with numpy
    (`np.argmin(...).item()`), which dynamo cannot trace: a graph break inside the level loop, so a compiled
    model ran the whole loop eagerly."""
    if not vq.quant_resi_enabled:
        return None
    return tuple(vq.quant_resi[level / max(vq._qr_num_levels - 1, 1)] for level in range(len(vq.levels)))


def _apply_quant_resi(vq, h_BLC: torch.Tensor, level: int) -> torch.Tensor:
    """Upstream's `_apply_quant_resi(h_BLC, level)` with the module picked by `_quant_resi_modules`."""
    modules = vq.__dict__["_lean_quant_resi"]
    if modules is None:
        return h_BLC
    h_BCL = h_BLC.transpose(-1, -2).contiguous()
    h_BCL = modules[level](h_BCL)
    return h_BCL.transpose(-1, -2).contiguous()


def lean_forward(self, z):
    """Upstream's `MultiscaleResidualVectorQuantizer.forward`, without the one-hot matrices."""
    z = z.float()
    B, L, C = z.shape
    z_no_grad = z.detach()

    z_rest = z_no_grad.clone()
    z_hat = torch.zeros_like(z_rest)

    z_hat_keep = []
    fine_drop_prob = self._current_fine_drop_prob()
    if self.training:
        self._fd_step += 1
    do_fine_drop = self.training and fine_drop_prob > 0.0 and _nested_dropout_draw(fine_drop_prob)
    fast_search = self.__dict__.get("_lean_fast_search")

    vq_loss = 0
    num_levels = len(self.levels)

    for i, level in enumerate(self.levels):
        emb_i = self.embeddings[i]
        vs_i = self.vqvae_vocab_sizes[i]

        if i != num_levels - 1:
            flat_input_BLC = self._down_for_quant(z_rest, i, level)
        else:
            flat_input_BLC = z_rest
        flat_input = flat_input_BLC.reshape(-1, C)

        if fast_search is None:
            indices = nearest_codes(flat_input, emb_i.weight).view(B, level)
        else:
            indices = fast_nearest_codes(flat_input, emb_i.weight, fast_search).view(B, level)

        if self.training:
            decay = self._get_ema_decay_level(i)
            ema_cs = getattr(self, f"ema_cluster_size_{i}")
            ema_w = getattr(self, f"ema_w_{i}")
            counts, dw = ema_statistics(indices, flat_input, vs_i, ema_w.dtype)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                dist.all_reduce(dw, op=dist.ReduceOp.SUM)
            ema_cs.data.mul_(decay).add_(counts, alpha=1 - decay)
            n = ema_cs.data.sum()
            smoothed = (ema_cs.data + self.epsilon) / (n + vs_i * self.epsilon) * n
            ema_w.data.mul_(decay).add_(dw, alpha=1 - decay)
            emb_i.weight.data.copy_(ema_w.data / smoothed.unsqueeze(1))
            if self.restart_threshold > 0:
                self._restart_dead_codes(flat_input.detach(), ema_cs.data, ema_w.data, emb_i)

        q_BLC = emb_i(indices)
        # Straight-through estimator at level 0 only, as upstream.
        if i == 0 and self.learned_l1_sampling:
            q_BLC = flat_input_BLC + (q_BLC - flat_input_BLC).detach()

        if i != num_levels - 1:
            quantized = self._up_to_full(q_BLC, i, L)
        else:
            quantized = q_BLC

        quantized = _apply_quant_resi(self, quantized, i)

        z_hat = z_hat + quantized
        if do_fine_drop:
            z_hat_keep.append(z_hat)
        z_rest = z_rest - quantized

        vq_loss = vq_loss + self.commitment_cost * F.mse_loss(z_hat.detach(), z)
        vq_loss = vq_loss + F.mse_loss(z_hat, z_no_grad)

        # upstream: `codebook_hit[indices] = 1`; index_put_ with a Python 1 copies a CPU scalar to the device
        # (a blocking host-to-device copy on CUDA), index_fill_ passes the 1 to the kernel. Same result.
        getattr(self, f"codebook_hit_{i}").index_fill_(0, indices.view(B * level), 1)

    vq_loss = vq_loss / num_levels
    if do_fine_drop and len(z_hat_keep) >= 2:
        kmin = max(self.fine_drop_min_keep - 1, 0)
        kmax = len(z_hat_keep) - 2
        if kmax >= kmin:
            z_hat = _nested_dropout_prefix(z_hat_keep, kmin, kmax)
    z_hat = z + (z_hat - z).detach()

    per_level_codebook_utilization, global_codebook_utilization = codebook_utilization(self)

    return (
        z_hat,
        vq_loss,
        per_level_codebook_utilization,
        global_codebook_utilization,
        0.1,
    )


def codebook_utilization(vq) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's per-level and global codebook utilization (shares of `codebook_hit_*` set), as float64
    tensors instead of Python floats. The numbers are upstream's: the counts are whole numbers, exact in
    float64, and float64 division rounds them as Python's `/` does; `.tolist()` or `float()` gives upstream's
    values (the tests compare them).

    On CUDA and CPU they stay on the device: upstream reads every level's count with `.item()`, a host
    synchronisation per level and forward, and a graph break. MPS has no float64, so there the counts (int64)
    are read once, for all levels (one synchronisation per forward instead of upstream's 12), and divided on
    the host: the tensors are on the CPU."""
    sizes = [int(size) for size in vq.vqvae_vocab_sizes[: len(vq.levels)]]
    counts = [torch.sum(getattr(vq, f"codebook_hit_{i}")) for i in range(len(sizes))]
    if counts and counts[0].device.type == "mps":
        counts = [count.to("cpu") for count in torch.stack(counts).to("cpu").unbind()]
    hits = [count.double() for count in counts]
    # divided by Python numbers: no host-to-device copy of a tensor of sizes
    per_level = torch.stack([hit / float(size) for hit, size in zip(hits, sizes, strict=True)])
    return per_level, torch.stack(hits).sum() / float(sum(sizes))


def require_fast_code_search_support() -> None:
    """Refuse `train.fast_code_search` on a torch without what it uses: `torch.cond` (the per-level decision
    inside `torch.compile`) and the cuBLAS settings `_exact_sum_flags` switches. (`torch.library.custom_op`,
    `torch.compiler.disable` and `torch.compiler.is_compiling` are older than the torch>=2.5 floor.)"""
    missing = [name for name, present in (
        ("torch.cond", hasattr(torch, "cond")),
        *((f"torch._C.{name}", hasattr(torch._C, name)) for pair in _REDUCTION_FLAGS.values() for name in pair),
    ) if not present]
    if missing:
        raise RuntimeError(f"train.fast_code_search needs {', '.join(missing)}, which torch {torch.__version__} "
                           f"does not have; switch the option off or use a newer torch")


def use_lean_quantizer(vq: torch.nn.Module, fast_code_search: bool = False) -> None:
    """Replace the training forward of this quantizer instance by `lean_forward`; with `fast_code_search`
    the nearest codes are found by `fast_nearest_codes` (`train.fast_code_search`).

    Call it before anything else wraps `vq.forward` (`without_autocast` wraps whatever is there)."""
    if type(vq).__name__ != "MultiscaleResidualVectorQuantizer":
        raise TypeError(f"train.lean_quantizer reimplements MultiscaleResidualVectorQuantizer.forward, "
                        f"not {type(vq).__name__}")
    if "forward" in vq.__dict__:
        raise RuntimeError("the quantizer's forward is already overridden; apply the lean forward first")
    if fast_code_search:
        require_fast_code_search_support()
    # plain attributes (in __dict__, not registered): no change to the state dict or the module tree
    vq.__dict__["_lean_quant_resi"] = _quant_resi_modules(vq)
    vq.__dict__["_lean_fast_search"] = FastSearch(tf32_matmul=fp32_matmul_may_use_tf32()) if fast_code_search \
        else None
    vq.forward = types.MethodType(lean_forward, vq)


def check_fast_search_tf32(vq: torch.nn.Module) -> None:
    """Refuse to go on when `torch.backends.cuda.matmul.allow_tf32` changed since `use_lean_quantizer` recorded it in
    the fast search's settings: the error bound of the FP32 path (`fp32_path_error`) was set up for the recorded
    value, and the matmuls (eager or compiled) follow the current one. The trainer calls it before every forward (on
    the host; nothing is read inside the compiled model). Nothing to check without `train.fast_code_search`."""
    options = vq.__dict__.get("_lean_fast_search")
    if options is not None and options.tf32_matmul != fp32_matmul_may_use_tf32():
        raise RuntimeError(
            f"torch.backends.cuda.matmul.allow_tf32 is {fp32_matmul_may_use_tf32()} now, {options.tf32_matmul} when "
            f"train.fast_code_search was set up: its FP32 error bound assumes the setting it was set up with. Set it "
            f"before the trainer is built and leave it")


def fast_code_search_note(fast_code_search: bool, compiled: bool, device_type: str) -> str | None:
    """A warning for `train.fast_code_search` without `train.compile` on CUDA, else None: eagerly every level's
    decision (full FP32 path or not) is read on the host, one blocking synchronisation per level and forward (12 at
    TinyStories size); compiled it stays on the device (`torch.cond`)."""
    if fast_code_search and not compiled and device_type == "cuda":
        return ("train.fast_code_search without train.compile: every level's FP32-path decision is read on the "
                "host, a blocking synchronisation per level and forward; with train.compile=true it stays on the GPU")
    return None
