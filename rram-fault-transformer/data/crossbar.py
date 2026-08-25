"""Crossbar array representation for RRAM fault injection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config
from data.fault_models import FAULT_MODELS


@dataclass
class Cell:
    """A single RRAM cell in the crossbar."""

    row: int
    col: int
    state: int = 0  # current resistance level, 0..num_levels-1
    fault: str = "none"  # key into FAULT_MODELS

    @property
    def is_faulty(self) -> bool:
        return self.fault != "none"


class Crossbar:
    """An M x N multilevel RRAM crossbar array.

    Cells are addressable by (row, col). Faults are injected per cell (and,
    for coupling faults, per adjacent pair) and can be exported as a dense
    fault-type-code matrix for training data or model output comparison.
    """

    def __init__(self, rows: int, cols: int, num_levels: int = config.NUM_LEVELS):
        self.rows = rows
        self.cols = cols
        self.num_levels = num_levels
        self.cells: list[list[Cell]] = [
            [Cell(row=i, col=j) for j in range(cols)] for i in range(rows)
        ]
        # (row, col) -> partner (row, col) for coupling faults, aggressor and
        # victim both point at each other.
        self.coupling_pairs: dict[tuple[int, int], tuple[int, int]] = {}

    def __getitem__(self, idx: tuple[int, int]) -> Cell:
        i, j = idx
        return self.cells[i][j]

    def inject_fault(self, row: int, col: int, fault_name: str) -> None:
        """Set the fault type at (row, col). Must be a key in FAULT_MODELS."""
        if fault_name not in FAULT_MODELS:
            raise ValueError(f"unknown fault type: {fault_name}")
        self.cells[row][col].fault = fault_name

    def inject_coupling(self, aggressor: tuple[int, int], victim: tuple[int, int]) -> None:
        """Mark a coupling fault between two adjacent cells."""
        self.inject_fault(*aggressor, "Coupling")
        self.inject_fault(*victim, "Coupling")
        self.coupling_pairs[aggressor] = victim
        self.coupling_pairs[victim] = aggressor

    def clear(self) -> None:
        for row in self.cells:
            for cell in row:
                cell.fault = "none"
                cell.state = 0
        self.coupling_pairs.clear()

    def fault_matrix(self) -> np.ndarray:
        """Export the fault distribution as an (rows, cols) int matrix of
        fault-type codes (see config.FAULT_TYPES for the code -> name map)."""
        mat = np.zeros((self.rows, self.cols), dtype=np.int64)
        for i in range(self.rows):
            for j in range(self.cols):
                mat[i, j] = FAULT_MODELS[self.cells[i][j].fault].code
        return mat

    def defect_rate(self) -> float:
        total = self.rows * self.cols
        faulty = sum(
            1 for row in self.cells for cell in row if cell.is_faulty
        )
        return faulty / total

    def adjacent_pairs(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """All horizontally/vertically adjacent cell coordinate pairs."""
        pairs = []
        for i in range(self.rows):
            for j in range(self.cols):
                if j + 1 < self.cols:
                    pairs.append(((i, j), (i, j + 1)))
                if i + 1 < self.rows:
                    pairs.append(((i, j), (i + 1, j)))
        return pairs

    def __repr__(self) -> str:
        return (
            f"Crossbar({self.rows}x{self.cols}, q={self.num_levels}, "
            f"defect_rate={self.defect_rate():.3f})"
        )
