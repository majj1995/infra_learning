"""Pure, model-independent tensor-shape and KV-cache calculations."""


def merged_visual_tokens(
    grid_t: int, grid_h: int, grid_w: int, spatial_merge_size: int
) -> int:
    """Return visual-token count after square spatial merging.

    ``grid_t`` is retained because video-like inputs can contribute multiple
    temporal grids.  The spatial dimensions must tile exactly into merge
    squares; otherwise the formula would hide a processor configuration error.
    """
    _require_positive(
        grid_t=grid_t,
        grid_h=grid_h,
        grid_w=grid_w,
        spatial_merge_size=spatial_merge_size,
    )
    if grid_h % spatial_merge_size or grid_w % spatial_merge_size:
        raise ValueError("spatial grid dimensions must be divisible by spatial_merge_size")
    return grid_t * (grid_h // spatial_merge_size) * (grid_w // spatial_merge_size)


def kv_cache_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    sequence_length: int,
    bytes_per_element: int,
    batch_size: int = 1,
) -> int:
    """Return bytes for a dense key/value cache, including both K and V."""
    _require_positive(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sequence_length=sequence_length,
        bytes_per_element=bytes_per_element,
        batch_size=batch_size,
    )
    return (
        batch_size
        * num_layers
        * 2
        * num_kv_heads
        * sequence_length
        * head_dim
        * bytes_per_element
    )


def _require_positive(**dimensions: int) -> None:
    """Raise a uniform error before any shape arithmetic receives invalid input."""
    for name, value in dimensions.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
