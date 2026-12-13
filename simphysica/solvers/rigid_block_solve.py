# ruff: noqa: UP018, RUF046
# Warp uses explicit casts to declare mutable kernel locals.
"""Exact small Hessian components for multi-tree elliptic Newton solves.

Connectivity is rebuilt from every current upper Hessian, including elliptic
friction terms. No contact, factor, convergence or line-search approximation is
made. Components of at most 32 DOFs are factored independently; a world with a
larger component is left to the caller's full bordered solve. Workspace belongs
to each solver context and is safe for CUDA graph replay.
"""

import numpy as np
import warp as wp

from .hessian_solve import _small

_CAPACITY = 32


@wp.func
def _root(parent: wp.array2d[int], world: int, node: int):
    while parent[world, node] != node:
        node = parent[world, node]
    return node


@wp.kernel
def _reset(parent: wp.array2d[int]):
    w, t = wp.tid()
    parent[w, t] = t


@wp.kernel
def _connect(
    h: wp.array3d[float],
    tree: wp.array[int],
    done: wp.array[bool],
    parent: wp.array2d[int],
):
    w, i, j = wp.tid()
    if done[w] or i >= j or tree[i] == tree[j] or h[w, i, j] == 0.0:
        return
    a = _root(parent, w, tree[i])
    b = _root(parent, w, tree[j])
    while a != b:
        hi, lo = wp.max(a, b), wp.min(a, b)
        old = wp.atomic_min(parent, w, hi, lo)
        a = _root(parent, w, lo)
        b = _root(parent, w, old)


@wp.kernel
def _map(
    tree: wp.array[int],
    parent: wp.array2d[int],
    ids: wp.array3d[int],
    sizes: wp.array2d[int],
):
    w, t = wp.tid()
    n = int(0)
    for k in range(32):
        ids[w, t, k] = -1
    if parent[w, t] == t:
        for i in range(tree.shape[0]):
            if _root(parent, w, tree[i]) == t:
                if n < 32:
                    ids[w, t, n] = i
                n += 1
    sizes[w, t] = n


@wp.kernel
def _select(
    sizes: wp.array2d[int],
    done: wp.array[bool],
    full_done: wp.array[bool],
    block_done: wp.array[bool],
):
    w = wp.tid()
    overflow = bool(False)
    for t in range(sizes.shape[1]):
        if sizes[w, t] > 32:
            overflow = True
    full_done[w] = done[w] or not overflow
    for t in range(sizes.shape[1]):
        block_done[w * sizes.shape[1] + t] = done[w] or overflow or sizes[w, t] == 0


@wp.kernel
def _gather(
    h: wp.array3d[float],
    grad: wp.array2d[float],
    ids: wp.array3d[int],
    done: wp.array[bool],
    blocks: wp.array3d[float],
    rhs: wp.array2d[float],
):
    b, i, j = wp.tid()
    if done[b]:
        return
    w, t = b // ids.shape[1], b % ids.shape[1]
    gi, gj = ids[w, t, i], ids[w, t, j]
    value = float(0.0)
    if gi >= 0 and gj >= 0:
        value = h[w, gi, gj]
    elif i == j:
        value = 1.0
    blocks[b, i, j] = value
    if j == 0:
        v = float(0.0)
        if gi >= 0:
            v = grad[w, gi]
        rhs[b, i] = v


@wp.kernel
def _scatter(
    ids: wp.array3d[int],
    done: wp.array[bool],
    local: wp.array2d[float],
    output: wp.array2d[float],
):
    b, i = wp.tid()
    if done[b]:
        return
    w, t = b // ids.shape[1], b % ids.shape[1]
    gi = ids[w, t, i]
    if gi >= 0:
        output[w, gi] = local[b, i]


@wp.kernel
def _search_sums(
    full_done: wp.array[bool],
    done: wp.array[bool],
    grad: wp.array2d[float],
    search: wp.array2d[float],
    search_dot: wp.array[float],
    decrement: wp.array[float],
):
    w = wp.tid()
    if done[w] or not full_done[w]:
        return
    squared = float(0.0)
    dec = float(0.0)
    for i in range(search.shape[1]):
        direction = search[w, i]
        squared += direction * direction
        dec -= grad[w, i] * direction
    search_dot[w] = squared
    decrement[w] = dec


class BlockWorkspace:
    """Fixed storage; each launch derives connectivity from the current matrix."""

    def __init__(self, tree, ntree, nworld, device):
        self.tree = tree
        self.parent = wp.empty((nworld, ntree), dtype=int, device=device)
        self.ids = wp.empty((nworld, ntree, _CAPACITY), dtype=int, device=device)
        self.sizes = wp.empty((nworld, ntree), dtype=int, device=device)
        count = nworld * ntree
        self.full_done = wp.empty(nworld, dtype=bool, device=device)
        self.done = wp.empty(count, dtype=bool, device=device)
        self.blocks = wp.empty(
            (count, _CAPACITY, _CAPACITY), dtype=float, device=device
        )
        self.rhs = wp.empty((count, _CAPACITY), dtype=float, device=device)
        self.local = wp.empty_like(self.rhs)
        self.search_dot = wp.empty(count, dtype=float, device=device)
        self.decrement = wp.empty(count, dtype=float, device=device)
        self.changed = wp.ones(count, dtype=int, device=device)

    def solve(self, ctx):
        """Solve worlds whose components all fit; return the full-solve done mask."""
        nw, nt = self.parent.shape
        nv = self.tree.shape[0]
        wp.launch(_reset, self.parent.shape, inputs=[self.parent])
        wp.launch(
            _connect, (nw, nv, nv), inputs=[ctx.h, self.tree, ctx.done, self.parent]
        )
        wp.launch(_map, (nw, nt), inputs=[self.tree, self.parent, self.ids, self.sizes])
        wp.launch(_select, nw, inputs=[self.sizes, ctx.done, self.full_done, self.done])
        wp.launch(
            _gather,
            self.blocks.shape,
            inputs=[ctx.h, ctx.grad, self.ids, self.done, self.blocks, self.rhs],
        )
        wp.launch_tiled(
            _small(_CAPACITY),
            dim=nw * nt,
            inputs=[self.blocks, self.rhs, self.done, self.changed, False],
            outputs=[self.local, self.search_dot, self.decrement],
            block_dim=32,
        )
        wp.launch(
            _scatter,
            self.rhs.shape,
            inputs=[self.ids, self.done, self.local, ctx.search],
        )
        wp.launch(
            _search_sums,
            nw,
            inputs=[
                self.full_done,
                ctx.done,
                ctx.grad,
                ctx.search,
                ctx.search_dot,
                ctx.newton_decrement,
            ],
        )
        return self.full_done


def prepare_block_solve(m, d):
    """Workspace for exact partitioned direction solves of a multi-tree model.

    Small systems keep the single dense factor and get None, as do CPU models.
    Tree labels are immutable model metadata, read once before graph capture;
    all dynamic decisions stay on GPU.
    """
    if m.nv < 64 or not m.dof_treeid.device.is_cuda:
        return None
    trees = m.dof_treeid.numpy()
    if np.any(trees < 0) or len(np.unique(trees)) < 2:
        return None
    device = m.dof_treeid.device
    tree = wp.array(trees, dtype=int, device=device)
    return BlockWorkspace(tree, int(trees.max()) + 1, d.nworld, device)
