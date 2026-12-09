"""The two worlds a dream can run in, behind one interface (docs/project/plan.md, sections 2.2 and 2.7).

`ModelWorld` is the frozen world model cut into three calls: the colour head given the colour rule, the mask head
given the selection, the next-grid head given the transformation. Inside, the chain is soft exactly as in
`WorldModelStage.predict` (the colour softmax feeds the mask head, the mask sigmoid feeds the next-grid head), so the
logits equal `predict`'s (tests/test_world.py). Outside, the actor sees only what the interpreter also defines: the
arg-max colour and the mask thresholded at 0.5. Every predicted grid goes through `predicted_next_state`, which copies
padding from the input.

`InterpreterWorld` gives the exact colour, mask and next grid from arc3's interpreter, through persistent workers. It
is the control arm's world, and the real environment's.

Both take their tokens from the same frozen encoder. A batch is set with `reset(grids)`; then each step is
`colour(c)`, `mask(s)`, `next(t)`, in that order, and `next` makes the new grids current.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from arc3_dreamer.interp_pool import InterpreterPool

PAD = -1
SIZES = (23, 5, 18)


def load_stage(run_dir, device):
    """The trained world model of `run_dir`, frozen, built without its training data (I-have-a-dreamer's loader)."""
    from src.dreamer.search.network_arms import load_search_model
    stage = load_search_model(Path(run_dir), device).stage
    encoder = stage.modules["state_encoder"]
    if getattr(encoder, "use_grid_statistics", False):
        raise ValueError("the dreamer reads grids only; this model needs grid statistics")
    return stage


class Encoder:
    """The frozen state encoder: (B, H, W) padded grids -> tokens (B, P + H*W, D) and padding mask (B, P + H*W)."""

    def __init__(self, stage, autocast: bool = False):
        self.module = stage.modules["state_encoder"]
        self.prefix = self.module.num_prefix_tokens
        self.device = next(self.module.parameters()).device
        self.autocast = autocast and self.device.type == "cuda"

    @torch.no_grad()
    def __call__(self, grids: torch.Tensor):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
            tokens, pad = self.module(grids.to(self.device).long(), return_tokens=True)
        return tokens.float(), pad


class ModelWorld:
    def __init__(self, stage, autocast: bool = False):
        if getattr(stage, "holistic", False):
            raise ValueError("a holistic model needs the whole triple before its colour head runs, so it cannot be "
                             "cut into three calls; use an actor without the look-ahead (docs/project/decisions.md, decision 5)")
        self.stage = stage
        self.encoder = Encoder(stage, autocast)
        self.device = self.encoder.device
        self.autocast = autocast and self.device.type == "cuda"
        m = stage.modules
        self.colour_head, self.mask_head, self.next_head = m["color_head"], m["mask_head"], m["next_state_head"]

    _FIELDS = (("color", "action_colour"), ("selection", "action_selection"), ("transform", "action_transform"))

    def _embed(self, which: int, index: torch.Tensor):
        """The action embedding exactly as `predict` computes it (`WorldModelStage.embed_action`)."""
        name, field = self._FIELDS[which]
        return self.stage.embed_action(name, {field: index.long().to(self.device)})

    def _ctx(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast)

    # ---- state ---------------------------------------------------------------------------------------------------- #
    def reset(self, grids: torch.Tensor, tokens=None, pad=None):
        self.grids = grids.to(self.device).long()
        if tokens is None:
            tokens, pad = self.encoder(self.grids)
        self.tokens, self.pad = tokens, pad

    # ---- the three calls ------------------------------------------------------------------------------------------ #
    @torch.no_grad()
    def colour(self, c: torch.Tensor):
        with self._ctx():
            logits, self._refined = self.colour_head(self.tokens, self.pad, self._embed(0, c), self.grids)
        self._colour_probabilities = logits.float().softmax(dim=1)
        self.last_colour_logits = logits.float()
        return logits.argmax(dim=1)

    @torch.no_grad()
    def mask(self, s: torch.Tensor):
        with self._ctx():
            logits, self._refined = self.mask_head(self._refined, self.pad, self._colour_probabilities.to(self._refined.dtype),
                                                   self._embed(1, s))
        self.last_mask_logits = logits.float()
        self._mask_input = logits.float().sigmoid()
        rows = self.grids.shape[0]
        return (self._mask_input > 0.5).view(rows, *self.grids.shape[1:]) & (self.grids != PAD)

    @torch.no_grad()
    def next(self, t: torch.Tensor):
        from src.dreamer.stages.world_model import predicted_next_state
        rows = self.grids.shape[0]
        with self._ctx():
            logits = self.next_head(self._refined, self.pad, self._colour_probabilities.to(self._refined.dtype),
                                    self._mask_input.to(self._refined.dtype), self._embed(2, t), self.grids)
        logits = logits.float().view(rows, *self.grids.shape[1:], -1)
        self.last_next_logits = logits
        nxt = predicted_next_state(logits, self.grids).view(rows, *self.grids.shape[1:])
        self.grids = nxt.long()
        self.tokens, self.pad = self.encoder(self.grids)
        return self.grids

    def apply(self, triples: torch.Tensor):
        triples = triples.to(self.device)
        self.colour(triples[:, 0])
        self.mask(triples[:, 1])
        return self.next(triples[:, 2])

    @torch.no_grad()
    def enumerate(self, chunk: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """The colour of every rule (B, 23) and the mask of every (rule, selection) (B, 23, 5, H, W), as the actor
        reads them. 23 colour-head and 115 mask-head rows per grid, in chunks of `chunk` grids."""
        n_c, n_s, _ = SIZES
        rows, shape = self.grids.shape[0], self.grids.shape[1:]
        colours = torch.empty(rows, n_c, dtype=torch.long, device=self.device)
        masks = torch.empty(rows, n_c, n_s, *shape, dtype=torch.bool, device=self.device)
        rules = torch.arange(n_c, device=self.device)
        sels = torch.arange(n_s, device=self.device)
        for lo in range(0, rows, chunk):
            hi = min(rows, lo + chunk)
            b = hi - lo
            tok = self.tokens[lo:hi].repeat_interleave(n_c, 0)
            pad = self.pad[lo:hi].repeat_interleave(n_c, 0)
            grid = self.grids[lo:hi].repeat_interleave(n_c, 0)
            with self._ctx():
                logits, refined = self.colour_head(tok, pad, self._embed(0, rules.repeat(b)), grid)
            probabilities = logits.float().softmax(1)
            colours[lo:hi] = logits.argmax(1).view(b, n_c)
            refined = refined.repeat_interleave(n_s, 0)
            pad = pad.repeat_interleave(n_s, 0)
            with self._ctx():
                mask_logits, _ = self.mask_head(refined, pad, probabilities.repeat_interleave(n_s, 0).to(refined.dtype),
                                                self._embed(1, sels.repeat(b * n_c)))
            grid = grid.repeat_interleave(n_s, 0)
            m = (mask_logits.float().sigmoid() > 0.5).view(-1, *shape) & (grid != PAD)
            masks[lo:hi] = m.view(b, n_c, n_s, *shape)
        return colours, masks

    @torch.no_grad()
    def chain_logits(self, grids, triples):
        """Logits of the three calls for given triples: for the equality test against `stage.predict`."""
        self.reset(grids)
        self.colour(triples[:, 0])
        self.mask(triples[:, 1])
        self.next(triples[:, 2])
        return self.last_colour_logits, self.last_mask_logits, self.last_next_logits


class InterpreterWorld:
    """The interpreter in place of the model's heads; the encoder still supplies the tokens."""

    def __init__(self, encoder: Encoder, workers: int = 0, pool: Optional[InterpreterPool] = None):
        self.encoder = encoder
        self.device = encoder.device
        self.pool = pool or InterpreterPool(workers)
        self.failed = None
        self.encode = True

    def reset(self, grids: torch.Tensor, tokens=None, pad=None, encode: bool = True):
        self.grids = grids.to(self.device).long()
        self.pool.set(grids.detach().cpu().numpy().astype(np.int8))
        self.encode = encode
        if tokens is None and encode:
            tokens, pad = self.encoder(self.grids)
        self.tokens, self.pad = tokens, pad

    def replace(self, rows: torch.Tensor, grids: torch.Tensor):
        """Replace some rows of the batch (the real environment's resets)."""
        self.pool.replace(rows.cpu().numpy(), grids.cpu().numpy().astype(np.int8))
        self.grids[rows.to(self.device)] = grids.to(self.device).long()
        tokens, pad = self.encoder(self.grids[rows.to(self.device)])
        self.tokens[rows.to(self.device)] = tokens
        self.pad[rows.to(self.device)] = pad

    def colour(self, c: torch.Tensor):
        colours, failed = self.pool.colour(c.cpu().numpy())
        self.failed = failed
        return torch.as_tensor(colours, device=self.device).long()

    def mask(self, s: torch.Tensor):
        masks, failed = self.pool.mask(s.cpu().numpy())
        self.failed = self.failed | failed
        return torch.as_tensor(masks, device=self.device)

    def next(self, t: torch.Tensor):
        nxt, failed = self.pool.next(t.cpu().numpy())
        self.failed = self.failed | failed
        self.grids = torch.as_tensor(nxt, device=self.device).long()
        if self.encode:
            self.tokens, self.pad = self.encoder(self.grids)
        return self.grids

    def apply(self, triples: torch.Tensor):
        _, _, nxt, failed = self.pool.apply(triples.cpu().numpy())
        self.failed = failed
        self.grids = torch.as_tensor(nxt, device=self.device).long()
        if self.encode:
            self.tokens, self.pad = self.encoder(self.grids)
        return self.grids

    def enumerate(self):
        colours, masks = self.pool.enumerate()
        return torch.as_tensor(colours, device=self.device).long(), torch.as_tensor(masks, device=self.device)

    def close(self):
        self.pool.close()
