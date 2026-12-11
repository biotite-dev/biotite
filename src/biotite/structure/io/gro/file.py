__name__ = "biotite.structure.io.gro"
__author__ = "Daniel Bauer, Patrick Kunzmann"
__all__ = ["GROFile"]

from collections.abc import Iterable
from datetime import datetime
from typing import Any, overload
import numpy as np
from biotite.file import InvalidFileError, TextFile
from biotite.structure.atoms import AtomArray, AtomArrayStack
from biotite.structure.box import is_orthogonal
from biotite.structure.error import BadStructureError
from biotite.structure.repair import infer_elements
from biotite.typing import XYZ, M, N, NDArray1, NDArray2

_atom_records = {
    "res_id": (0, 5),
    "res_name": (5, 10),
    "atom_name": (10, 15),
    "atom_id": (15, 20),
    "coord_x": (20, 28),
    "coord_y": (28, 36),
    "coord_z": (36, 44),
    "v_x": (44, 52),
    "v_y": (52, 60),
    "v_z": (60, 68),
}


class GROFile(TextFile):
    r"""
    This class represents a GRO file.

    This class only provides support for reading/writing the pure atom
    information

    Examples
    --------
    Load a `\\*.gro` file, modify the structure and save the new
    structure into a new file:

    >>> import os.path
    >>> file = GROFile.read(os.path.join(path_to_structures, "1l2y.gro"))
    >>> array_stack = file.get_structure()
    >>> array_stack_mod = rotate(array_stack, [1,2,3])
    >>> file = GROFile()
    >>> file.set_structure(array_stack_mod)
    >>> file.write(os.path.join(path_to_directory, "1l2y_mod.gro"))
    """

    def get_model_count(self) -> int:
        """
        Get the number of models contained in this GRO file.

        Returns
        -------
        model_count : int
            The number of models.
        """
        model_count = 0
        for line in self.lines:
            if _is_int(line):
                model_count += 1
        return model_count

    @overload
    def get_structure(self, model: int) -> AtomArray[Any]: ...
    @overload
    def get_structure(self, model: None = None) -> AtomArrayStack[Any, Any]: ...
    def get_structure(
        self, model: int | None = None
    ) -> AtomArray[Any] | AtomArrayStack[Any, Any]:
        """
        Get an :class:`AtomArray` or :class:`AtomArrayStack` from the
        GRO file.

        Parameters
        ----------
        model : int, optional
            If this parameter is given, the function will return an
            :class:`AtomArray` from the atoms corresponding to the given
            model number (starting at 1).
            Negative values are used to index models starting from the
            last model instead of the first model.
            If this parameter is omitted, an :class:`AtomArrayStack`
            containing all models will be returned, even if the
            structure contains only one model.

        Returns
        -------
        array : AtomArray or AtomArrayStack
            The return type depends on the `model` parameter.
        """

        def _get_atom_line_i(
            model_start_i: int, model_atom_counts: int
        ) -> NDArray1[Any, np.integer]:
            """
            Helper function to get the indices of all atoms for a model
            """
            return np.arange(model_start_i + 1, model_start_i + 1 + model_atom_counts)

        def _set_box_dimen(
            box_param: list[float],
        ) -> NDArray2[XYZ, XYZ, np.floating] | None:
            """
            Helper function to create the box vectors from the values
            in the GRO file

            Parameters
            ----------
            box_param : list of float
                The box dimensions in the GRO file.

            Returns
            -------
            box_vectors : ndarray, dtype=float, shape=(3,3)
                The atom array compatible box vectors.
            """
            if not any(box_param):
                return None
            if len(box_param) == 3:
                x, y, z = box_param
                return np.array([[x, 0, 0], [0, y, 0], [0, 0, z]], dtype=float)
            elif len(box_param) == 9:
                x1, y2, z3, x2, x3, y1, y3, z1, z2 = box_param
                return np.array([[x1, x2, x3], [y1, y2, y3], [z1, z2, z3]], dtype=float)
            else:
                raise InvalidFileError(
                    f"Invalid amount of box parameters: {len(box_param)}"
                )

        # Line indices where a new model starts
        model_start_i = np.array(
            [i for i in range(len(self.lines)) if _is_int(self.lines[i])], dtype=int
        )

        # Number of atoms in each model
        model_atom_counts = np.array([int(self.lines[i]) for i in model_start_i])

        if model is None:
            # Check if all models have the same length
            if np.any(model_atom_counts != model_atom_counts[0]):
                raise BadStructureError(
                    "The models in the file have unequal "
                    "amount of atoms; give an explicit "
                    "model instead"
                )
            depth = len(model_start_i)
            length = model_atom_counts[0]
            array = AtomArrayStack(depth, length)

            # Line indices for annotation determination is determined
            # from model 1
            annot_i = _get_atom_line_i(model_start_i[0], length)
        else:
            if model == 0:
                raise ValueError("The model index must not be 0")
            # Negative models mean index starting from last model
            model = len(model_start_i) + model + 1 if model < 0 else model
            if model > len(model_start_i):
                raise ValueError(
                    f"The file has {len(model_start_i)} models, "
                    f"the given model {model} does not exist"
                )

            length = model_atom_counts[model - 1]
            array = AtomArray(length)

            annot_i = _get_atom_line_i(model_start_i[model - 1], length)

        # Replace empty strings for elements with guessed types
        # i is index in array, line_i is line index
        array.set_annotation("atom_id", np.empty(length, dtype=int))
        annot_lines = [self.lines[i] for i in annot_i]
        array.res_id[:] = [int(line[0:5]) for line in annot_lines]
        array.res_name[:] = [line[5:10].strip() for line in annot_lines]
        array.atom_name[:] = [line[10:15].strip() for line in annot_lines]
        array.atom_id[:] = [int(line[15:20]) for line in annot_lines]
        array.element = infer_elements(array.atom_name)

        # Fill in coordinates and boxes
        if isinstance(array, AtomArray):
            atom_i = annot_i
            # gro files use nm instead of A
            array.coord[:] = self._parse_coord(atom_i) * 10
            # Box is stored in last line (after coordinates)
            box_i = atom_i[-1] + 1
            box_param = [float(e) * 10 for e in self.lines[box_i].split()]
            array.box = _set_box_dimen(box_param)

        elif isinstance(array, AtomArrayStack):
            for m in range(len(model_start_i)):
                atom_i = _get_atom_line_i(model_start_i[m], model_atom_counts[m])
                array.coord[m] = self._parse_coord(atom_i) * 10
                # Box is stored in last line (after coordinates)
                box_i = atom_i[-1] + 1
                box_param = [float(e) * 10 for e in self.lines[box_i].split()]
                box = _set_box_dimen(box_param)
                # Create a box in the stack if not already existing
                # and the box is not a dummy
                if box is not None:
                    if array.box is None:
                        array.box = np.zeros((array.stack_depth(), 3, 3))
                    array.box[m] = box

        return array

    def _parse_coord(
        self, line_i: NDArray1[Any, np.integer]
    ) -> NDArray2[Any, XYZ, np.floating]:
        """
        Parse the coordinates from the given atom lines.
        """
        coord = [
            (float(line[20:28]), float(line[28:36]), float(line[36:44]))
            for line in (self.lines[i] for i in line_i)
        ]
        return np.array(coord, dtype=float).reshape(-1, 3)  # pyright: ignore[reportReturnType]

    def set_structure(
        self,
        array: AtomArray[N] | AtomArrayStack[M, N] | Iterable[AtomArray[N]],
    ) -> None:
        """
        Set the :class:`AtomArray` or :class:`AtomArrayStack` for the
        file.

        Parameters
        ----------
        array : AtomArray or AtomArrayStack or iterable of AtomArray
            The structure to be written.
            If a stack or an iterable of :class:`AtomArray` is given, multiple models
            will be written.
        """

        if isinstance(array, AtomArray):
            models = [array]
        else:
            models = list(array)
        # Only multi-model files get the model number in the comment line
        multiple_models = len(models) > 1

        self.lines = []
        fmt = "{:>5d}{:5s}{:>5s}{:>5d}{:>8.3f}{:>8.3f}{:>8.3f}"
        for model_i, model in enumerate(models):
            gro_res_id, gro_atom_id = _get_gro_ids(model)
            header = f"Generated by Biotite at {datetime.now()}"
            if multiple_models:
                header += f", model={model_i + 1}"
            self.lines.append(header)
            self.lines.append(str(model.array_length()))
            # Convert to Python objects up front, as indexing NumPy arrays is slow
            self.lines.extend(
                fmt.format(res_id, res_name, atom_name, atom_id, *coord)
                for res_id, res_name, atom_name, atom_id, coord in zip(
                    gro_res_id.tolist(),
                    model.res_name.tolist(),
                    model.atom_name.tolist(),
                    gro_atom_id.tolist(),
                    # gro format is in nm -> divide coords by 10
                    (model.coord / 10).tolist(),
                )
            )
            self.lines.append(_get_box_dimen(model))
        # Add terminal newline, since PyMOL requires it
        self.lines.append("")


def _get_box_dimen(array: AtomArray[Any]) -> str:
    """
    GRO files have the box dimensions as last line for each
    model.
    In case, the `box` attribute of the atom array is
    `None`, we simply use the min and max coordinates in xyz
    to get the correct size

    Parameters
    ----------
    array : AtomArray
        The atom array to get the box dimensions from.

    Returns
    -------
    box : str
        The box, properly formatted for GRO files.
    """
    if array.box is None:
        coord = array.coord
        bx, by, bz = (coord.max(axis=0) - coord.min(axis=0)) / 10
        return f"{bx:>8.3f} {by:>8.3f} {bz:>8.3f}"
    else:
        box = array.box
        if is_orthogonal(box):
            bx, by, bz = np.diag(box) / 10
            return f"{bx:>9.5f} {by:>9.5f} {bz:>9.5f}"
        else:
            box = box / 10
            box_elements = (
                box[0, 0],
                box[1, 1],
                box[2, 2],
                box[0, 1],
                box[0, 2],
                box[1, 0],
                box[1, 2],
                box[2, 0],
                box[2, 1],
            )
            return " ".join([f"{e:>9.5f}" for e in box_elements])


def _get_gro_ids(
    model: AtomArray[Any],
) -> tuple[NDArray1[Any, np.integer], NDArray1[Any, np.integer]]:
    """
    Get the GRO-compatible residue and atom IDs for a model.
    """
    if "atom_id" in model.get_annotation_categories():
        atom_id = model.atom_id
    else:
        atom_id = np.arange(1, model.array_length() + 1)
    # Atom IDs are supported up to 99999,
    # but negative IDs are also possible
    gro_atom_id = np.where(atom_id > 0, ((atom_id - 1) % 99999) + 1, atom_id)
    # Residue IDs are supported up to 9999,
    # but negative IDs are also possible
    gro_res_id = np.where(
        model.res_id > 0, ((model.res_id - 1) % 99999) + 1, model.res_id
    )
    return gro_res_id, gro_atom_id


def _is_int(string: str) -> bool:
    """
    Return ``True`` if the string can be parsed to an int.
    """
    # Fast path for atom and box lines, which always contain decimal points:
    # Avoid the costly exception handling
    if "." in string:
        return False
    try:
        int(string)
        return True
    except ValueError:
        return False
