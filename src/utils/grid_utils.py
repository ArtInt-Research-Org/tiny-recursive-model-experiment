"""
Grid-to-image conversion utilities for ARC-AGI tasks.
Converts integer grids to PIL images using ARC color palette.
"""

from typing import List, Tuple
from PIL import Image
import numpy as np


# ARC color palette (10 colors: 0-9)
ARC_COLORS = [
    (0, 0, 0),           # 0: black
    (0, 116, 217),       # 1: blue
    (255, 65, 54),       # 2: red
    (46, 204, 64),       # 3: green
    (255, 220, 0),       # 4: yellow
    (170, 170, 170),     # 5: grey
    (240, 18, 190),      # 6: magenta
    (255, 133, 27),      # 7: orange
    (127, 219, 255),     # 8: sky blue
    (135, 12, 37),       # 9: maroon
]


def grid_to_image(grid: List[List[int]], cell_size: int = 32) -> Image.Image:
    """
    Convert ARC grid (2D array of integers) to PIL Image.

    Args:
        grid: 2D list of integers (0-9) representing colors
        cell_size: Size of each cell in pixels

    Returns:
        PIL Image with ARC colors
    """
    if not grid or not grid[0]:
        raise ValueError("Grid cannot be empty")

    height = len(grid)
    width = len(grid[0])

    # Create image array
    img_array = np.zeros((height * cell_size, width * cell_size, 3), dtype=np.uint8)

    # Fill in cells
    for i, row in enumerate(grid):
        for j, color_idx in enumerate(row):
            if not (0 <= color_idx <= 9):
                raise ValueError(f"Invalid color index: {color_idx}")

            color = ARC_COLORS[color_idx]
            y_start = i * cell_size
            y_end = (i + 1) * cell_size
            x_start = j * cell_size
            x_end = (j + 1) * cell_size

            img_array[y_start:y_end, x_start:x_end] = color

    # Convert to PIL Image
    img = Image.fromarray(img_array, mode='RGB')
    return img


def image_to_grid(
    img: Image.Image,
    cell_size: int = 32
) -> List[List[int]]:
    """
    Convert PIL Image back to ARC grid (reverse of grid_to_image).

    Args:
        img: PIL Image
        cell_size: Size of each cell in pixels

    Returns:
        2D list of color indices (0-9)
    """
    img_array = np.array(img)
    height = img_array.shape[0] // cell_size
    width = img_array.shape[1] // cell_size

    grid = []
    for i in range(height):
        row = []
        for j in range(width):
            y_start = i * cell_size
            x_start = j * cell_size
            cell_color = tuple(img_array[y_start, x_start])

            # Find closest color in palette
            color_idx = _find_closest_color(cell_color)
            row.append(color_idx)
        grid.append(row)

    return grid


def _find_closest_color(rgb: Tuple[int, int, int]) -> int:
    """Find closest color in ARC palette to given RGB."""
    min_dist = float('inf')
    closest_idx = 0

    for idx, arc_color in enumerate(ARC_COLORS):
        dist = sum((rgb[i] - arc_color[i]) ** 2 for i in range(3))
        if dist < min_dist:
            min_dist = dist
            closest_idx = idx

    return closest_idx


def grids_equal(grid1: List[List[int]], grid2: List[List[int]]) -> bool:
    """Check if two grids are equal."""
    if len(grid1) != len(grid2):
        return False
    if not grid1 or not grid2:
        return True
    if len(grid1[0]) != len(grid2[0]):
        return False

    for row1, row2 in zip(grid1, grid2):
        if row1 != row2:
            return False

    return True
