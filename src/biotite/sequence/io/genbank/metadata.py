"""
Functions for obtaining metadata fields of a GenBank file.
"""

from __future__ import annotations

__name__ = "biotite.sequence.io.genbank"
__author__ = "Patrick Kunzmann, Natasha Jaffe"
__all__ = [
    "GenBankLocus",
    "get_locus",
    "get_definition",
    "get_accession",
    "get_version",
    "get_gi",
    "get_db_link",
    "get_source",
    "set_locus",
]

from dataclasses import dataclass
from biotite.file import InvalidFileError
from biotite.sequence.io.genbank.file import GenBankFile, GenBankRecord


@dataclass
class GenBankLocus:
    """
    The content of the *LOCUS* field of a GenBank or GenPept file.

    Attributes
    ----------
    name : str
        The locus name.
    length : int
        Sequence length.
    mol_type : str or None, optional
        The molecule type.
        Usually one of ``'DNA'``, ``'RNA'``, ``'Protein'`` or ``''``.
        ``None``, if the molecule type is not given.
    is_circular : bool, optional
        True, if the sequence is circular, false otherwise.
    division : str or None, optional
        The GenBank division to which the file belongs.
        ``None``, if the division is not given.
    date : str or None, optional
        The date of last modification.
        ``None``, if the date is not given.
    """

    name: str
    length: int
    mol_type: str | None = None
    is_circular: bool = False
    division: str | None = None
    date: str | None = None


def get_locus(gb_file: GenBankFile) -> GenBankLocus:
    """
    Parse the *LOCUS* field of a GenBank or GenPept file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *LOCUS* field from.

    Returns
    -------
    locus : GenBankLocus
        The content of the *LOCUS* field.

    Examples
    --------

    >>> import os.path
    >>> file = GenBankFile.read(os.path.join(path_to_sequences, "ec_bl21.gb"))
    >>> locus = get_locus(file)
    >>> print(locus.name)
    CP001509
    >>> print(locus.length)
    4558953
    >>> print(locus.mol_type)
    DNA
    >>> print(locus.is_circular)
    True
    >>> print(locus.division)
    BCT
    >>> print(locus.date)
    16-FEB-2017
    """
    lines = _expect_single_field(gb_file, "LOCUS").content
    # 'LOCUS' field has only one line
    locus_info = lines[0]

    fields = str(locus_info).split()

    # The first field will always be the ID
    name = fields[0]

    # The second field will always be the length followed
    # by units (eg 1224 aa)
    length = int(fields[1])

    # The third field *should* be the molecular type
    # but sometimes this is missing.  This gets tricky
    # because sometimes the next field, circular/linear,
    # is missing, too. The field after that, division,
    # is a 3 letter all caps token. Unfortunately, mol_type
    # is also often a 3 letter all caps token (eg DNA)!
    # Fortunately, GenBank publishes the set list of divisions
    # here: https://www.ncbi.nlm.nih.gov/genbank/samplerecord ,
    # so we can check against that set when determining whether
    # the current token represents the molecular type.
    divisions = (
        "PRI",  # primate sequences
        "ROD",  # rodent sequences
        "MAM",  # other mammalian sequences
        "VRT",  # other vertebrate sequences
        "INV",  # invertebrate sequences
        "PLN",  # plant, fungal, and algal sequences
        "BCT",  # bacterial sequences
        "VRL",  # viral sequences
        "PHG",  # bacteriophage sequences
        "SYN",  # synthetic sequences
        "UNA",  # unannotated sequences
        "EST",  # EST sequences (expressed sequence tags)
        "PAT",  # patent sequences
        "STS",  # STS sequences (sequence tagged sites)
        "GSS",  # GSS sequences (genome survey sequences)
        "HTG",  # HTG sequences (high-throughput genomic sequences)
        "HTC",  # unfinished high-throughput cDNA sequencing
        "ENV",  # environmental sampling sequences
        "CON",
        "TSA",  # transcriptome shotgun assembly sequences
    )

    # NOTE: Remember that fields[2] is the unit for length,
    #       eg bp or aa, so we move to fields[3] here.
    if fields[3] not in ("linear", "circular") and fields[3] not in divisions:
        mol_type = fields[3]
        next_idx = 4
    else:
        mol_type = None
        next_idx = 3

    # The next field should be the token 'linear' or 'circular',
    # but sometimes this is missing
    if "linear" == fields[next_idx]:
        is_circular = False
        next_idx += 1
    elif "circular" == fields[next_idx]:
        is_circular = True
        next_idx += 1
    else:
        is_circular = False

    # The next field should be the division, but it may be missing
    if next_idx < len(fields) and fields[next_idx] in divisions:
        division = fields[next_idx]
        next_idx += 1
    else:
        division = None

    # The last field is a date in the format DD-M-YYYY, but it may be missing
    date = fields[next_idx] if next_idx < len(fields) else None

    return GenBankLocus(name, length, mol_type, is_circular, division, date)


def get_definition(gb_file: GenBankFile) -> str:
    """
    Parse the *DEFINITION* field of a GenBank or GenPept file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *DEFINITION* field from.

    Returns
    -------
    definition : str
        Content of the *DEFINITION* field.

    Examples
    --------

    >>> import os.path
    >>> file = GenBankFile.read(os.path.join(path_to_sequences, "ec_bl21.gb"))
    >>> print(get_definition(file))
    Escherichia coli BL21(DE3), complete genome.
    """
    lines = _expect_single_field(gb_file, "DEFINITION").content
    return " ".join([line.strip() for line in lines])


def get_accession(gb_file: GenBankFile) -> str:
    """
    Parse the *ACCESSION* field of a GenBank or GenPept file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *ACCESSION* field from.

    Returns
    -------
    accession : str
        The accession ID of the file.

    Examples
    --------

    >>> import os.path
    >>> file = GenBankFile.read(os.path.join(path_to_sequences, "ec_bl21.gb"))
    >>> print(get_accession(file))
    CP001509
    """
    lines = _expect_single_field(gb_file, "ACCESSION").content
    # 'ACCESSION' field has only one line
    return lines[0]


def get_version(gb_file: GenBankFile) -> str:
    """
    Parse the version from the *VERSION* field of a GenBank or GenPept
    file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *VERSION* field from.

    Returns
    -------
    version : str
        Content of the *VERSION* field. Does not include GI.
    """
    lines = _expect_single_field(gb_file, "VERSION").content
    # 'VERSION' field has only one line
    return lines[0].split()[0]


def get_gi(gb_file: GenBankFile) -> int:
    """
    Parse the GI from the *VERSION* field of a GenBank or GenPept
    file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *VERSION* field from.

    Returns
    -------
    gi : str
        The GI of the file.
    """
    lines = _expect_single_field(gb_file, "VERSION").content
    # 'VERSION' field has only one line
    version_info = lines[0].split()
    if len(version_info) < 2 or "GI" not in version_info[1]:
        raise InvalidFileError("File does not contain GI")
    # Truncate GI
    return int(version_info[1][3:])


def get_db_link(gb_file: GenBankFile) -> dict[str, str]:
    """
    Parse the *DBLINK* field of a GenBank or GenPept file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *DBLINK* field from.

    Returns
    -------
    link_dict : dict
        A dictionary storing the database links, with the database
        name as key, and the corresponding ID as value.
        If a database links to multiple IDs, the value contains all of
        them, separated by ``', '``, as given in the file.

    Examples
    --------

    >>> file = GenBankFile()
    >>> file.append(GenBankRecord("DBLINK", [
    ...     "BioProject: PRJNA266248",
    ...     "Sequence Read Archive: SRR1639275, SRR1640127, SRR1640137,",
    ...     "SRR1640160, SRR1640171",
    ... ]))
    >>> for key, val in get_db_link(file).items():
    ...     print(key, ":", val)
    BioProject : PRJNA266248
    Sequence Read Archive : SRR1639275, SRR1640127, SRR1640137, SRR1640160, SRR1640171
    """
    lines = _expect_single_field(gb_file, "DBLINK").content
    link_dict = {}
    key = None
    for line in lines:
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            link_dict[key] = value.strip()
        elif key is not None:
            # A long list of IDs is continued in the following line(s)
            link_dict[key] += " " + line.strip()
        else:
            raise InvalidFileError("'DBLINK' field does not start with a database")
    return link_dict


def get_source(gb_file: GenBankFile) -> str:
    """
    Parse the *SOURCE* field of a GenBank or GenPept file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to read the *SOURCE* field from.

    Returns
    -------
    accession : str
        The name of the source organism.

    Examples
    --------

    >>> file = GenBankFile()
    >>> file.append(GenBankRecord("SOURCE", [
    ...     "Salmonella enterica subsp. enterica serovar Typhimurium str. ATCC",
    ...     "14028",
    ... ]))
    >>> print(get_source(file))
    Salmonella enterica subsp. enterica serovar Typhimurium str. ATCC 14028
    """
    lines = _expect_single_field(gb_file, "SOURCE").content
    return " ".join([line.strip() for line in lines])


def _expect_single_field(gb_file: GenBankFile, name: str) -> GenBankRecord:
    fields = gb_file.get_fields(name)
    if len(fields) == 0:
        raise InvalidFileError(f"File has no '{name}' field")
    if len(fields) > 1:
        raise InvalidFileError(f"File has multiple '{name}' fields")
    return fields[0]


def set_locus(gb_file: GenBankFile, locus: GenBankLocus) -> None:
    """
    Set the *LOCUS* field of a GenBank file.

    Parameters
    ----------
    gb_file : GenBankFile
        The GenBank file to be edited.
    locus : GenBankLocus
        The content of the *LOCUS* field.
    """
    mol_type = "" if locus.mol_type is None else locus.mol_type
    restype_abbr = "aa" if mol_type in ["", "Protein"] else "bp"
    circularity = "circular" if locus.is_circular else "linear"
    division = "" if locus.division is None else locus.division
    date = "" if locus.date is None else locus.date
    line = (
        f"{locus.name:18} {locus.length:>9} {restype_abbr} {mol_type:^10} "
        f"{circularity:8} {division:3} {date:11}"
    )
    gb_file.set_field(GenBankRecord("LOCUS", [line]))
