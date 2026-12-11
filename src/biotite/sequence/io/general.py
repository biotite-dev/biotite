"""
This module contains a convenience function for loading sequences from
general sequence files.
"""

from __future__ import annotations

__name__ = "biotite.sequence.io"
__author__ = "Patrick Kunzmann"
__all__ = ["load_sequence", "save_sequence", "load_sequences", "save_sequences"]

import os.path
from collections import OrderedDict
from os import PathLike
import numpy as np
from biotite.file import InvalidFileError
from biotite.sequence.seqtypes import NucleotideSequence, ProteinSequence
from biotite.sequence.sequence import Sequence


def load_sequence(file_path: PathLike[str] | str) -> Sequence:
    """
    Load a sequence from a sequence file without the need
    to manually instantiate a :class:`File` object.

    Internally this function uses a :class:`File` object, based on the
    file extension.

    Parameters
    ----------
    file_path : str
        The path to the sequence file.

    Returns
    -------
    sequence : Sequence
        The first sequence in the file.
    """
    # We only need the suffix here
    filename, suffix = os.path.splitext(file_path)
    if suffix in [".fasta", ".fa", ".mpfa", ".fna", ".fsa"]:
        from biotite.sequence.io.fasta import FastaFile, get_sequence

        file = FastaFile.read(file_path)
        return get_sequence(file)
    elif suffix in [".fastq", ".fq"]:
        from biotite.sequence.io.fastq import FastqFile

        # Quality scores are irrelevant for this function
        # -> Offset is irrelevant
        file = FastqFile.read(file_path, offset=FastqFile.Offset.SANGER)
        # Get first sequence
        try:
            seq_str, _ = next(iter(file.values()))
        except StopIteration:
            raise InvalidFileError("File does not contain any sequence")
        sequence = NucleotideSequence(seq_str)
        return sequence
    elif suffix in [".gb", ".gbk", ".gp"]:
        from biotite.sequence.io.genbank import GenBankFile, get_sequence

        format = "gp" if suffix == ".gp" else "gb"
        file = GenBankFile.read(file_path)
        return get_sequence(file, format)
    else:
        raise ValueError(f"Unknown file format '{suffix}'")


def save_sequence(file_path: PathLike[str] | str, sequence: Sequence) -> None:
    """
    Save a sequence into a sequence file without the need
    to manually instantiate a :class:`File` object.

    Internally this function uses a :class:`File` object, based on the
    given file extension.

    Parameters
    ----------
    file_path : str
        The path to the sequence file.
    sequence : Sequence
        The sequence to be saved.
    """
    # We only need the suffix here
    filename, suffix = os.path.splitext(file_path)
    if suffix in [".fasta", ".fa", ".mpfa", ".fna", ".fsa"]:
        from biotite.sequence.io.fasta import FastaFile, set_sequence

        file = FastaFile()
        set_sequence(file, sequence)
        file.write(file_path)
    elif suffix in [".fastq", ".fq"]:
        from biotite.sequence.io.fastq import FastqFile

        # Quality scores are irrelevant for this function
        # -> Offset is irrelevant
        file = FastqFile(offset=FastqFile.Offset.SANGER)
        # Scores are set to 0 since no score information is supplied
        scores = np.zeros(len(sequence))
        file["sequence"] = str(sequence), scores
        file.write(file_path)
    elif suffix in [".gb", ".gbk", ".gp"]:
        from biotite.sequence.io.genbank import (
            GenBankFile,
            GenBankLocus,
            set_locus,
            set_sequence,
        )

        file = GenBankFile()
        if not isinstance(sequence, (NucleotideSequence, ProteinSequence)):
            raise TypeError(
                "GenBank files require a NucleotideSequence or ProteinSequence"
            )
        # The molecule type determines the unit of the sequence length
        mol_type = "DNA" if isinstance(sequence, NucleotideSequence) else None
        set_locus(file, GenBankLocus("sequence", len(sequence), mol_type))
        set_sequence(file, sequence)
        file.write(file_path)
    else:
        raise ValueError(f"Unknown file format '{suffix}'")


def load_sequences(file_path: PathLike[str] | str) -> dict[str, Sequence]:
    """
    Load multiple sequences from a sequence file without the need
    to manually instantiate a :class:`File` object.

    Internally this function uses a :class:`File` object, based on the
    file extension.

    Parameters
    ----------
    file_path : str
        The path to the sequence file.

    Returns
    -------
    sequences : dict of (str, Sequence)
        The sequences in the file.
        This dictionary maps each header name to
        the respective sequence.
    """
    # We only need the suffix here
    filename, suffix = os.path.splitext(file_path)
    if suffix in [".fasta", ".fa", ".mpfa", ".fna", ".fsa"]:
        from biotite.sequence.io.fasta import FastaFile, get_sequences

        file = FastaFile.read(file_path)
        return get_sequences(file)
    elif suffix in [".fastq", ".fq"]:
        from biotite.sequence.io.fastq import FastqFile

        # Quality scores are irrelevant for this function
        # -> Offset is irrelevant
        file = FastqFile.read(file_path, offset=FastqFile.Offset.SANGER)
        return {
            identifier: NucleotideSequence(seq_str)
            for identifier, (seq_str, scores) in file.items()
        }
    elif suffix in [".gb", ".gbk", ".gp"]:
        from biotite.sequence.io.genbank import MultiFile, get_definition, get_sequence

        file = MultiFile.read(file_path)
        format = "gp" if suffix == ".gp" else "gb"
        sequences = OrderedDict()
        for f in file:
            sequences[get_definition(f)] = get_sequence(f, format)
        return sequences
    else:
        raise ValueError(f"Unknown file format '{suffix}'")


def save_sequences(
    file_path: PathLike[str] | str, sequences: dict[str, Sequence]
) -> None:
    """
    Save multiple sequences into a sequence file without the need
    to manually instantiate a :class:`File` object.

    Internally this function uses a :class:`File` object, based on the
    given file extension.

    Parameters
    ----------
    file_path : str
        The path to the sequence file.
    sequences : dict of (str, Sequence)
        The sequences to be saved. The dictionary maps a header name
        to a sequence.
    """
    # We only need the suffix here
    filename, suffix = os.path.splitext(file_path)
    if suffix in [".fasta", ".fa", ".mpfa", ".fna", ".fsa"]:
        from biotite.sequence.io.fasta import FastaFile, set_sequences

        file = FastaFile()
        set_sequences(file, sequences)
        file.write(file_path)
    elif suffix in [".fastq", ".fq"]:
        from biotite.sequence.io.fastq import FastqFile

        # Quality scores are irrelevant for this function
        # -> Offset is irrelevant
        file = FastqFile(offset=FastqFile.Offset.SANGER)
        for identifier, sequence in sequences.items():
            # Scores are set to 0 since no score information is supplied
            scores = np.zeros(len(sequence))
            file[identifier] = str(sequence), scores
        file.write(file_path)
    elif suffix in [".gb", ".gbk", ".gp"]:
        raise NotImplementedError(
            "Writing GenBank files containing multiple records is currently "
            "not supported"
        )
    else:
        raise ValueError(f"Unknown file format '{suffix}'")
