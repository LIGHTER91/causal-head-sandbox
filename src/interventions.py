from __future__ import annotations

from transformer_lens import utils


LAST_POS = -1


def make_ablate_head_hook(head_idx: int):
    """Zero the selected head only at the final position."""

    def hook_fn(value, hook):
        value = value.clone()
        value[:, LAST_POS, head_idx, :] = 0.0
        return value

    return hook_fn


def make_patch_head_hook(clean_cache, head_idx: int):
    """Patch one head from the clean cache into the corrupted run at the final position."""

    def hook_fn(value, hook):
        clean_value = clean_cache[hook.name]
        value = value.clone()
        value[:, LAST_POS, head_idx, :] = clean_value[:, LAST_POS, head_idx, :]
        return value

    return hook_fn


def ablate_single_head(model, tokens, layer: int, head_idx: int):
    hook_name = utils.get_act_name("z", layer)
    return model.run_with_hooks(
        tokens,
        return_type="logits",
        fwd_hooks=[(hook_name, make_ablate_head_hook(head_idx))],
    )


def patch_single_head_from_clean(model, corrupt_tokens, clean_cache, layer: int, head_idx: int):
    hook_name = utils.get_act_name("z", layer)
    return model.run_with_hooks(
        corrupt_tokens,
        return_type="logits",
        fwd_hooks=[(hook_name, make_patch_head_hook(clean_cache, head_idx))],
    )
