# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only

from typing import Any, Dict, List, Optional

import torch
from typing_extensions import override

from mergekit.architecture import WeightInfo
from mergekit.common import ImmutableMap, ModelReference
from mergekit.graph import Task
from mergekit.merge_methods.base import (
    ConfigParameterDef,
    MergeMethod,
    MergeTensorInput,
)
from mergekit.merge_methods.rectify_embed import rectify_embed_sizes


class KarcherTask(Task[torch.Tensor]):
    """
    Task for merging model weights using the Riemannian (Karcher) mean algorithm.

    The Karcher mean provides a geometrically meaningful way to average points on a manifold,
    which is particularly useful for merging model weights that can be interpreted as points
    on a hypersphere.
    """

    gather_tensors: MergeTensorInput
    weight_info: WeightInfo
    max_iter: int
    tol: float
    filter_wise: bool = False

    def uses_accelerator(self) -> bool:
        return True

    def arguments(self) -> Dict[str, Task]:
        return {"tensors": self.gather_tensors}

    def execute(self, tensors: Dict[ModelReference, torch.Tensor]) -> torch.Tensor:
        if len(tensors) == 1:
            return list(tensors.values())[0]

        # Extract tensors and prepare for merging
        model_tensors = list(tensors.values())

        # Ensure all tensors have compatible shapes
        for i in range(1, len(model_tensors)):
            rectify_embed_sizes(self.weight_info, [model_tensors[0], model_tensors[i]])

        # Calculate weights (equal by default)
        alphas = [1.0 / len(model_tensors)] * len(model_tensors)

        # Apply Karcher mean algorithm
        return karcher_merge_tensors(
            model_tensors, alphas, max_iter=self.max_iter, tol=self.tol, filter_wise=self.filter_wise
        )

    def group_label(self) -> Optional[str]:
        return self.gather_tensors.group_label()


class KarcherMerge(MergeMethod):
    """
    Implementation of the Karcher mean merge method.

    This method merges model weights using the Riemannian (Karcher) mean concept,
    which provides a geometrically meaningful way to average points on a manifold.
    """

    def name(self) -> str:
        return "karcher"

    @override
    def pretty_name(self) -> Optional[str]:
        return "Karcher Mean"

    @override
    def reference_url(self) -> Optional[str]:
        return "https://en.wikipedia.org/wiki/Karcher_mean"

    def parameters(self) -> List[ConfigParameterDef]:
        return [
            ConfigParameterDef(name="filter_wise", required=False, default_value=False),
            ConfigParameterDef(name="max_iter", required=False, default_value=10),
            ConfigParameterDef(name="tol", required=False, default_value=1e-5),
        ]

    def make_task(
        self,
        *,
        output_weight: WeightInfo,
        tensors: MergeTensorInput,
        parameters: ImmutableMap[str, Any],
        tensor_parameters: ImmutableMap[ModelReference, ImmutableMap[str, Any]],
        base_model: Optional[ModelReference],
        **_kwargs,
    ) -> Task:
        # Use default values from parameters() if not provided
        filter_wise = parameters.get("filter_wise", False)
        max_iter = parameters["max_iter"] if "max_iter" in parameters else 10
        tol = parameters["tol"] if "tol" in parameters else 1e-5

        return KarcherTask(
            gather_tensors=tensors,
            weight_info=output_weight,
            max_iter=max_iter,
            tol=tol,
            filter_wise=filter_wise,
        )


def karcher_merge_tensors(tensors, alphas, max_iter=10, tol=1e-5, filter_wise=False):
    """
    Implements weight fusion based on the Riemannian (Karcher) mean concept.

    Args:
        tensors: List of tensors to merge
        alphas: List of weights for each tensor
        max_iter: Maximum number of iterations for the Karcher mean algorithm
        tol: Convergence tolerance
        filter_wise: If True, merge per-row independently

    Returns:
        Merged tensor using Karcher mean algorithm
    """
    if len(tensors) == 1:
        return tensors[0]

    if filter_wise and tensors[0].dim() >= 2:
        out_shape = tensors[0].shape
        R, D = out_shape[0], tensors[0][0].numel()
        ts = torch.stack([t.float().reshape(R, D) for t in tensors], dim=0)  # (N, R, D)
        norms = torch.linalg.norm(ts, dim=-1)  # (N, R)
        safe_norms = norms.clamp(min=tol).unsqueeze(-1)  # (N, R, 1)
        unit_vecs = torch.where(norms.unsqueeze(-1) < tol, torch.zeros_like(ts), ts / safe_norms)

        a_tensor = torch.tensor(alphas, dtype=ts.dtype, device=ts.device).view(-1, 1, 1)
        u = (a_tensor * unit_vecs).sum(dim=0)  # (R, D)
        u_norm = torch.linalg.norm(u, dim=-1, keepdim=True)
        u = torch.where(u_norm > tol, u / u_norm, unit_vecs[0])

        active = torch.ones(R, dtype=torch.bool, device=u.device)
        for _ in range(max_iter):
            if not active.any():
                break
            dot = (u.unsqueeze(0) * unit_vecs).sum(dim=-1).clamp(-1.0, 1.0)  # (N, R)
            theta = torch.arccos(dot)
            sin_theta = torch.sin(theta).clamp(min=tol)
            log_vecs = (theta / sin_theta).unsqueeze(-1) * (unit_vecs - dot.unsqueeze(-1) * u.unsqueeze(0))
            T = (a_tensor * log_vecs).sum(dim=0)  # (R, D)
            norm_T = torch.linalg.norm(T, dim=-1)  # (R,)

            active = active & (norm_T >= tol)
            safe_nT = norm_T.clamp(min=tol).unsqueeze(-1)
            u_new = torch.cos(norm_T).unsqueeze(-1) * u + torch.sin(norm_T).unsqueeze(-1) * (T / safe_nT)
            u_new = u_new / torch.linalg.norm(u_new, dim=-1, keepdim=True).clamp(min=tol)
            u = torch.where(active.unsqueeze(-1), u_new, u)

        s = (torch.tensor(alphas, dtype=ts.dtype, device=ts.device).unsqueeze(-1) * norms).sum(dim=0).unsqueeze(-1)
        return (s * u).reshape(out_shape).to(tensors[0].dtype)

    # Calculate norms and unit vectors
    norms = []
    units = []
    for t in tensors:
        t_float = t.float()
        n = torch.linalg.norm(t_float)
        n_val = n.item()
        if n_val == 0.0:
            norms.append(0.0)
            units.append(torch.zeros_like(t))
        else:
            norms.append(n_val)
            units.append((t / n).to(t.dtype))

    # Select non-zero weight vectors
    valid_indices = [i for i, n in enumerate(norms) if n > tol]
    if not valid_indices:
        return torch.zeros_like(tensors[0])

    valid_alphas = [alphas[i] for i in valid_indices]
    alpha_sum = sum(valid_alphas)
    normalized_alphas = [a / alpha_sum for a in valid_alphas]
    valid_units = [units[i] for i in valid_indices]

    # Initial guess: Normalized weighted arithmetic mean
    u = torch.zeros_like(valid_units[0])
    for a, ui in zip(normalized_alphas, valid_units):
        u += a * ui
    norm_u = torch.linalg.norm(u.float()).item()
    if norm_u < tol:
        u = valid_units[0].clone()
    else:
        u = (u / norm_u).to(u.dtype)

    # Iterative Karcher mean computation
    for _ in range(max_iter):
        T = torch.zeros_like(u)
        for a, ui in zip(normalized_alphas, valid_units):
            # Flatten tensor for dot product calculation
            dot = torch.clamp(torch.dot(u.flatten(), ui.flatten()), -1.0, 1.0)
            theta = torch.arccos(dot)
            theta_val = theta.item()
            if theta_val < tol:
                continue
            else:
                # Ensure tensor operations
                sin_theta = torch.sin(theta)
                T += a * (theta / sin_theta) * (ui - dot * u)

        # Convert norm_T to tensor
        norm_T = torch.linalg.norm(T.float())
        if norm_T.item() < tol:
            break

        # Use tensor for trigonometric calculations
        cos_norm_T = torch.cos(norm_T)
        sin_norm_T = torch.sin(norm_T)
        u = (cos_norm_T * u + sin_norm_T * (T / norm_T)).to(u.dtype)

        # Ensure u is a unit vector
        u_norm = torch.linalg.norm(u.float())
        if u_norm.item() > tol:
            u = (u / u_norm).to(u.dtype)

    # Global scale: Weighted sum of original tensor norms (including zero vectors)
    s = 0.0
    for a, n in zip(alphas, norms):
        s += a * n

    return s * u
