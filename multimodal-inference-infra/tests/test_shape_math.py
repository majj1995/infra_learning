import pytest

from labs.common.shape_math import merged_visual_tokens, kv_cache_bytes


def test_merged_visual_token_count():
    """A wrong merge divisor or omitted temporal grid must change this result."""
    assert merged_visual_tokens(1, 32, 48, 2) == 384


def test_kv_cache_counts_keys_and_values():
    """Omitting the key/value factor must halve this independently derived byte count."""
    assert kv_cache_bytes(2, 4, 8, 16, 2, batch_size=1) == 4096


@pytest.mark.parametrize(
    ("grid_t", "grid_h", "grid_w", "spatial_merge_size"),
    [
        (0, 32, 48, 2),
        (1, -1, 48, 2),
        (1, 32, 48, 0),
    ],
)
def test_merged_visual_tokens_rejects_nonpositive_dimensions(
    grid_t: int, grid_h: int, grid_w: int, spatial_merge_size: int
):
    with pytest.raises(ValueError):
        merged_visual_tokens(grid_t, grid_h, grid_w, spatial_merge_size)


@pytest.mark.parametrize(("grid_h", "grid_w"), [(31, 48), (32, 47)])
def test_merged_visual_tokens_rejects_nondivisible_spatial_grid(
    grid_h: int, grid_w: int
):
    with pytest.raises(ValueError):
        merged_visual_tokens(1, grid_h, grid_w, 2)


@pytest.mark.parametrize(
    ("num_layers", "num_kv_heads", "head_dim", "sequence_length", "bytes_per_element", "batch_size"),
    [
        (0, 4, 8, 16, 2, 1),
        (2, -1, 8, 16, 2, 1),
        (2, 4, 0, 16, 2, 1),
        (2, 4, 8, -1, 2, 1),
        (2, 4, 8, 16, 0, 1),
        (2, 4, 8, 16, 2, 0),
    ],
)
def test_kv_cache_bytes_rejects_nonpositive_dimensions(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    sequence_length: int,
    bytes_per_element: int,
    batch_size: int,
):
    with pytest.raises(ValueError):
        kv_cache_bytes(
            num_layers,
            num_kv_heads,
            head_dim,
            sequence_length,
            bytes_per_element,
            batch_size=batch_size,
        )
