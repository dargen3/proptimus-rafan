import numpy as np
from ase.data import covalent_radii
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

# Perception of covalent bonds from the distances of atoms.
# Reimplementation of the "connect the dots" method of RDKit (Code/GraphMol/FileParsers/ProximityBonds.cpp,
# Copyright (C) 2013-2017 Greg Landrum and NextMove Software, BSD 3-Clause license, https://github.com/rdkit/rdkit).
BOND_TOLERANCE = 0.45  # A, added to the sum of covalent radii
MIN_BOND_LENGTH = 0.4  # A
# only atoms of these elements (B, C, N, O, Si, P, S, Ge, As, Se, Sb, Te) can be bonded to another residue
INTER_RESIDUE_ELEMENTS = [5, 6, 7, 8, 14, 15, 16, 32, 33, 34, 51, 52]


def bond_graph(atomic_numbers, positions, residues, residue_numbers, is_water):
    """Symmetric sparse matrix of covalent bonds.
    residues are unique indices of residues, residue_numbers are their numbers in the structure file."""
    n_atoms = len(atomic_numbers)
    radii = covalent_radii[atomic_numbers]
    i, j = cKDTree(positions).query_pairs(2 * radii.max() + BOND_TOLERANCE, output_type="ndarray").T
    distances = np.linalg.norm(positions[i] - positions[j], axis=1)
    can_bond_residues = np.isin(atomic_numbers, INTER_RESIDUE_ELEMENTS) & ~is_water
    bonded = ((distances >= MIN_BOND_LENGTH)
              & (distances <= radii[i] + radii[j] + BOND_TOLERANCE)
              & ((residues[i] == residues[j]) | (can_bond_residues[i] & can_bond_residues[j])))
    neighbours = [set() for _ in range(n_atoms)]
    for a, b in zip(i[bonded].tolist(), j[bonded].tolist()):
        neighbours[a].add(b)
        neighbours[b].add(a)

    def remove_bond(a, b):
        neighbours[a].discard(b)
        neighbours[b].discard(a)

    # hydrogen keeps only one bond: preferably to a heavy atom, then the shortest one within the residue
    for h in np.nonzero(atomic_numbers == 1)[0].tolist():
        if len(neighbours[h]) < 2:
            continue
        bonded_hydrogens = [a for a in neighbours[h] if atomic_numbers[a] == 1]
        if bonded_hydrogens and len(bonded_hydrogens) < len(neighbours[h]):
            remove_bond(h, bonded_hydrogens[-1])
        if len(neighbours[h]) == 1:
            continue
        candidates = [a for a in neighbours[h] if residue_numbers[a] == residue_numbers[h]]
        nearest = min(candidates, key=lambda a: np.linalg.norm(positions[a] - positions[h]), default=None)
        for a in list(neighbours[h]):
            if a != nearest:
                remove_bond(h, a)

    rows = [a for a in range(n_atoms) for _ in neighbours[a]]
    cols = [b for a in range(n_atoms) for b in sorted(neighbours[a])]
    return csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_atoms, n_atoms))
