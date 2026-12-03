import json
from pathlib import Path
import numpy as np
import requests
import shape_complementarity
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

# The chains forming the two sides of the interface in each structure
INTERFACES = {
    "1igy": (["A"], ["B"]),
    "1ncb": (["A"], ["B", "C"]),
    "4zxb": (["A", "B"], ["E"]),
    "5zng": (["A"], ["B"]),
}
# The atom radii that `shape_complementarity` uses internally
RADII_URL = (
    "https://raw.githubusercontent.com/cytokineking/sc-rs/v1.0.0/atomic_radii.json"
)
STRUCTURE_DIR = Path(__file__).parents[1] / "pdb"
OUTPUT_FILE = Path(__file__).parent / "sc.json"


def load_structure(pdb_id):
    pdbx_file = pdbx.BinaryCIFFile.read(STRUCTURE_DIR / f"{pdb_id}.bcif")
    atoms = pdbx.get_structure(pdbx_file, model=1, use_author_fields=False)
    return atoms[struc.filter_canonical_amino_acids(atoms) & ~atoms.hetero]


def matches(name, pattern):
    """
    Reimplementation of the wildcard matching in `shape_complementarity`.
    """
    if "*" in pattern:
        return name.startswith(pattern[: pattern.index("*")])
    return name == pattern


def find_radius(radii, res_name, atom_name):
    """
    Reimplementation of the radius assignment in `shape_complementarity`:
    The first matching entry is taken.
    """
    for entry in radii:
        if matches(res_name, entry["residue"]) and matches(atom_name, entry["atom"]):
            return entry["radius"]
    raise ValueError(f"No radius for atom '{atom_name}' in residue '{res_name}'")


if __name__ == "__main__":
    radii = requests.get(RADII_URL).json()

    data = {"radii": {}, "sc": {}}
    for pdb_id, (chains_1, chains_2) in INTERFACES.items():
        atoms = load_structure(pdb_id)
        atoms = atoms[np.isin(atoms.chain_id, chains_1 + chains_2)]
        for res_name, atom_name in zip(
            atoms.res_name.tolist(), atoms.atom_name.tolist()
        ):
            data["radii"].setdefault(res_name, {})[atom_name] = find_radius(
                radii, res_name, atom_name
            )
        data["sc"][pdb_id] = {
            "chains": [chains_1, chains_2],
            "value": shape_complementarity.from_biotite(atoms, chains_1, chains_2).sc,
        }

    with open(OUTPUT_FILE, "w") as file:
        json.dump(data, file, indent=4, sort_keys=True)
