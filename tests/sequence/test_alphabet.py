import itertools
import pickle
import numpy as np
import pytest
import biotite.sequence as seq
import biotite.sequence.align as align
from biotite.sequence.reduced import _implied_probabilities as implied_probabilities

test_cases = {
    "A": [0],
    "D": [3],
    "ABC": [
        0,
        1,
        2,
    ],
    "ABAFF": [0, 1, 0, 5, 5],
}


@pytest.fixture
def alphabet_symbols():
    return "ABCDEF"


@pytest.mark.parametrize(
    ["symbols", "exp_code", "use_letter_alphabet"],
    zip(
        list(test_cases.keys()) * 2,
        list(test_cases.values()) * 2,
        [False] * len(test_cases) + [True] * len(test_cases),
    ),
)
def test_encoding(alphabet_symbols, symbols, exp_code, use_letter_alphabet):
    if use_letter_alphabet:
        alph = seq.LetterAlphabet(alphabet_symbols)
    else:
        alph = seq.Alphabet(alphabet_symbols)

    if len(symbols) == 1:
        assert alph.encode(symbols[0]) == exp_code[0]
    else:
        assert list(alph.encode_multiple(symbols)) == list(exp_code)


@pytest.mark.parametrize(
    ["exp_symbols", "code", "use_letter_alphabet"],
    zip(
        list(test_cases.keys()) * 2,
        list(test_cases.values()) * 2,
        [False] * len(test_cases) + [True] * len(test_cases),
    ),
)
def test_decoding(alphabet_symbols, exp_symbols, code, use_letter_alphabet):
    if use_letter_alphabet:
        alph = seq.LetterAlphabet(alphabet_symbols)
    else:
        alph = seq.Alphabet(alphabet_symbols)

    code = np.array(code, dtype=np.uint8)
    if len(code) == 1:
        assert alph.decode(code[0]) == exp_symbols[0]
    else:
        assert list(alph.decode_multiple(code)) == list(exp_symbols)


@pytest.mark.parametrize("use_letter_alphabet", [False, True])
@pytest.mark.parametrize("is_single_val", [False, True])
def test_error(alphabet_symbols, use_letter_alphabet, is_single_val):
    if use_letter_alphabet:
        alph = seq.LetterAlphabet(alphabet_symbols)
    else:
        alph = seq.Alphabet(alphabet_symbols)

    if is_single_val:
        with pytest.raises(seq.AlphabetError):
            alph.encode("G")
        with pytest.raises(seq.AlphabetError):
            alph.encode(42)
        with pytest.raises(seq.AlphabetError):
            alph.decode(len(alphabet_symbols))
        with pytest.raises(seq.AlphabetError):
            alph.decode(-1)
    else:
        with pytest.raises(seq.AlphabetError):
            alph.encode_multiple("G")
        with pytest.raises(seq.AlphabetError):
            alph.encode_multiple([42])
        with pytest.raises(seq.AlphabetError):
            alph.decode_multiple(np.array([len(alphabet_symbols)]))
        with pytest.raises(seq.AlphabetError):
            alph.decode_multiple(np.array([-1]))


@pytest.mark.parametrize(
    "symbols",
    [
        "ABC",
        b"ABC",
        ["A", "B", "C"],
        np.array(["A", "B", "C"]),
        np.array([b"A", b"B", b"C"]),
    ],
)
def test_input_types(alphabet_symbols, symbols):
    """
    'LetterAlphabet' handles different input iterable types in different
    ways.
    Assert that all ways work.
    """
    alph = seq.LetterAlphabet(alphabet_symbols)
    code = alph.encode_multiple(symbols)
    conv_symbols = alph.decode_multiple(code)

    if isinstance(symbols, bytes):
        symbols = symbols.decode("ASCII")
    assert list(conv_symbols) == list(
        [
            symbol.decode("ASCII") if isinstance(symbol, bytes) else symbol
            for symbol in symbols
        ]
    )


@pytest.mark.parametrize("use_letter_alphabet", [False, True])
def test_length(alphabet_symbols, use_letter_alphabet):
    if use_letter_alphabet:
        alph = seq.LetterAlphabet(alphabet_symbols)
    else:
        alph = seq.Alphabet(alphabet_symbols)
    assert len(alph) == len(alphabet_symbols)


@pytest.mark.parametrize("use_letter_alphabet", [False, True])
def test_contains(alphabet_symbols, use_letter_alphabet):
    if use_letter_alphabet:
        alph = seq.LetterAlphabet(alphabet_symbols)
    else:
        alph = seq.Alphabet(alphabet_symbols)
    assert "D" in alph


@pytest.mark.parametrize(
    ["source_alph_symbols", "target_alph_symbols"],
    [
        ("A", "AB"),
        (["foo", "bar"], ["bar", "foo", 42]),
        ("ACGT", "AGTC"),
        ("ACGT", "ACGNT"),
        (np.arange(0, 1000), np.arange(999, -1, -1)),
    ],
)
def test_alphabet_mapper(source_alph_symbols, target_alph_symbols):
    CODE_LENGTH = 10000
    source_alph = seq.Alphabet(source_alph_symbols)
    target_alph = seq.Alphabet(target_alph_symbols)
    mapper = seq.AlphabetMapper(source_alph, target_alph)

    ref_sequence = seq.GeneralSequence(source_alph)
    rng = np.random.default_rng(0)
    ref_sequence.code = rng.integers(len(source_alph), size=CODE_LENGTH, dtype=int)

    test_sequence = seq.GeneralSequence(target_alph)
    test_sequence.code = mapper[ref_sequence.code]

    assert test_sequence.symbols == ref_sequence.symbols


@pytest.mark.parametrize(
    ["alphabets", "common_alph"],
    [
        (
            [
                seq.NucleotideSequence.alphabet_ambiguous,
                seq.NucleotideSequence.alphabet_unambiguous,
            ],
            seq.NucleotideSequence.alphabet_ambiguous,
        ),
        (
            [
                seq.NucleotideSequence.alphabet_unambiguous,
                seq.NucleotideSequence.alphabet_ambiguous,
            ],
            seq.NucleotideSequence.alphabet_ambiguous,
        ),
        (
            [
                seq.ProteinSequence.alphabet_unambiguous,
                seq.ProteinSequence.alphabet_ambiguous,
                seq.ProteinSequence.alphabet_unambiguous,
            ],
            seq.ProteinSequence.alphabet_ambiguous,
        ),
        (
            [
                seq.ProteinSequence.alphabet_unambiguous,
                seq.ProteinSequence.alphabet_unambiguous,
            ],
            seq.ProteinSequence.alphabet_unambiguous,
        ),
    ],
)
def test_common_alphabet(alphabets, common_alph):
    """
    Check if :func:`common_alphabet()` correctly identifies the common
    alphabet in a simple known test case
    """
    assert seq.common_alphabet(alphabets) == common_alph


def test_common_alphabet_no_common():
    """
    Check if :func:`common_alphabet()` correctly identifies that no
    common alphabet exists in a simple known test case.
    """
    assert (
        seq.common_alphabet(
            [
                seq.NucleotideSequence.alphabet_unambiguous,
                seq.ProteinSequence.alphabet_unambiguous,
            ]
        )
        is None
    )


def test_pickle(alphabet_symbols):
    """
    Check that a :class:`LetterAlphabet` survives a pickle round-trip unchanged.

    This needs to be tested as the :class:`LetterAlphabet` contains a
    :class:`AlphabetCodec` instance implemented in Rust
    """
    alph = seq.LetterAlphabet(alphabet_symbols)
    restored = pickle.loads(pickle.dumps(alph))
    code = alph.encode_multiple("ABF")

    assert restored.encode_multiple("ABF").tolist() == code.tolist()
    assert (
        restored.decode_multiple(code).tolist() == alph.decode_multiple(code).tolist()
    )


@pytest.mark.parametrize("reduction", list(seq.ReducedAlphabet.Reduction))
@pytest.mark.parametrize("seed", range(5))
def test_reduced_alphabet(reduction, seed):
    """
    Reducing a random protein sequence maps two residues to the same symbol
    if and only if they are in the same group, maps ambiguous symbols to
    ``X`` and the alphabet survives pickling.
    """
    alphabet = seq.ReducedAlphabet(reduction)
    rng = np.random.default_rng(seed)
    symbols = seq.ProteinSequence.alphabet_ambiguous.get_symbols()
    sequence = seq.ProteinSequence("".join(rng.choice(symbols, 100)))

    reduced = alphabet.reduce(sequence)

    assert reduced.alphabet == alphabet
    group_of = {aa: i for i, group in enumerate(alphabet.groups) for aa in group}
    for symbol, reduced_symbol in zip(sequence.symbols, reduced.symbols):
        if symbol in group_of:
            assert reduced_symbol == alphabet.groups[group_of[symbol]][0]
        else:
            assert reduced_symbol == "X"
    assert pickle.loads(pickle.dumps(alphabet)) == alphabet


@pytest.mark.parametrize(
    "reduction",
    [
        # Missing amino acid
        "A KR EDNQ C G H ILVM FYW P",
        # Duplicate amino acid
        "A KR EDNQ C G H ILVM FYW P STA",
        # Ambiguous symbol
        "A KR EDNQ C G H ILVM FYW P ST X",
    ],
)
def test_reduced_alphabet_invalid(reduction):
    """
    Reductions that do not partition the 20 canonical amino acids are
    rejected.
    """
    with pytest.raises(ValueError):
        seq.ReducedAlphabet(reduction)


def test_reduced_alphabet_equality():
    """
    Reduced alphabets are only equal if their groups are equal, even if
    their symbols are the same.
    """
    alphabet = seq.ReducedAlphabet("AKR EDNQ C G H ILVM FYW P ST")
    other = seq.ReducedAlphabet("AK EDNQR C G H ILVM FYW P ST")
    assert alphabet.get_symbols() == other.get_symbols()
    assert alphabet != other
    assert alphabet == seq.ReducedAlphabet(" AKR  EDNQ C G H ILVM FYW P ST")


def _canonical_scores(matrix):
    """
    Get the scores between the 20 canonical amino acids.
    """
    codes = matrix.get_alphabet1().encode_multiple(
        seq.ProteinSequence.alphabet_unambiguous.get_symbols()
    )
    return matrix.score_matrix()[np.ix_(codes, codes)]


@pytest.fixture(scope="module", params=["BLOSUM62", "VTML80", "BLOSUM45", "BLOSUM80"])
def matrix(request):
    alphabet = seq.ProteinSequence.alphabet_ambiguous
    return align.SubstitutionMatrix(alphabet, alphabet, request.param)


def test_implied_probabilities(matrix):
    """
    The probabilities and the scale estimated from a substitution matrix
    should reproduce the scores of the matrix.
    The background frequencies should be the marginal distribution of the
    probabilities of aligned pairs.
    """
    scale, background, joint = implied_probabilities(matrix)

    assert scale > 0
    assert np.all(background > 0)
    assert np.sum(background) == pytest.approx(1)
    assert np.exp(scale * _canonical_scores(matrix)) @ background == pytest.approx(1)
    assert joint.tolist() == joint.T.tolist()
    assert np.sum(joint, axis=0) == pytest.approx(background)
    assert np.log(joint / np.outer(background, background)) / scale == pytest.approx(
        _canonical_scores(matrix)
    )


@pytest.mark.parametrize(
    "reduction",
    [
        " ".join(seq.ProteinSequence.alphabet_unambiguous.get_symbols()),
        seq.ReducedAlphabet.Reduction.TSSS_16,
        seq.ReducedAlphabet.Reduction.LINCLUST_12,
        seq.ReducedAlphabet.Reduction.MURPHY_5,
        "ACDEFGHIKLMNPQRSTVWY",
    ],
    ids=["trivial", "TSSS_16", "LINCLUST_12", "MURPHY_5", "single_group"],
)
def test_reduce_matrix(matrix, reduction):
    """
    The scores of a reduced substitution matrix should be equal to the
    scores computed from the summed probabilities of each pair of groups.
    This implies that groups containing a single amino acid keep their scores
    with each other and that their scores are the same in the rectangular
    matrix.
    """
    canonical_alphabet = seq.ProteinSequence.alphabet_unambiguous
    alphabet = seq.ReducedAlphabet(reduction)
    n_groups = len(alphabet.groups)
    scale, background, joint = implied_probabilities(matrix)
    groups = [canonical_alphabet.encode_multiple(group) for group in alphabet.groups]

    reduced_matrix = alphabet.reduce_matrix(matrix)
    rectangular_matrix = alphabet.reduce_matrix(matrix, rectangular=True)

    assert reduced_matrix.get_alphabet1() == alphabet
    assert reduced_matrix.get_alphabet2() == alphabet
    assert reduced_matrix.is_symmetric()
    assert rectangular_matrix.get_alphabet1() == canonical_alphabet
    assert rectangular_matrix.get_alphabet2() == alphabet
    reduced_scores = reduced_matrix.score_matrix()
    rectangular_scores = rectangular_matrix.score_matrix()
    assert np.all(reduced_scores[-1] == -1)
    assert np.all(reduced_scores[:, -1] == -1)
    assert np.all(rectangular_scores[:, -1] == -1)
    for i, j in itertools.product(range(n_groups), repeat=2):
        odds = np.sum(joint[np.ix_(groups[i], groups[j])]) / (
            np.sum(background[groups[i]]) * np.sum(background[groups[j]])
        )
        assert reduced_scores[i, j] == round(np.log(odds) / scale)
        if len(groups[i]) == 1:
            assert rectangular_scores[groups[i][0], j] == reduced_scores[i, j]
        if len(groups[i]) == 1 and len(groups[j]) == 1:
            assert reduced_scores[i, j] == matrix.get_score(
                alphabet.groups[i], alphabet.groups[j]
            )
    for i, j in itertools.product(range(len(canonical_alphabet)), range(n_groups)):
        odds = np.sum(joint[i, groups[j]]) / (
            background[i] * np.sum(background[groups[j]])
        )
        assert rectangular_scores[i, j] == round(np.log(odds) / scale)


@pytest.mark.parametrize(
    ["method", "linkage"],
    [
        ("mutual_information", "average"),
        ("correlation", "single"),
        ("correlation", "complete"),
        ("correlation", "average"),
    ],
)
def test_reduced_alphabet_from_matrix(matrix, method, linkage):
    """
    For each number of groups, the alphabet clustered from a substitution
    matrix should partition the amino acids into ordered groups.
    The alphabet with one group less should be obtained by merging the two
    groups, which fit best according to a trivial implementation of the
    method.
    """
    canonical_alphabet = seq.ProteinSequence.alphabet_unambiguous
    _, background, joint = implied_probabilities(matrix)
    correlation = np.corrcoef(_canonical_scores(matrix))
    link = {"single": np.max, "complete": np.min, "average": np.mean}[linkage]

    def fit(groups, i, j):
        """
        The measure for merging two of the given groups.
        """
        if method == "correlation":
            return link(
                [
                    correlation[canonical_alphabet.encode(symbol_i)][
                        canonical_alphabet.encode(symbol_j)
                    ]
                    for symbol_i in groups[i]
                    for symbol_j in groups[j]
                ]
            )
        return _mutual_information(_merge(groups, i, j), background, joint)

    alphabets = [
        seq.ReducedAlphabet.from_matrix(matrix, n_groups, method, linkage)
        for n_groups in range(20, 0, -1)
    ]

    assert alphabets[0].groups == canonical_alphabet.get_symbols()
    for alphabet, merged_alphabet in zip(alphabets[:-1], alphabets[1:]):
        groups = alphabet.groups
        assert len(merged_alphabet.groups) == len(groups) - 1
        # The groups are ordered
        codes = [canonical_alphabet.encode_multiple(group) for group in groups]
        assert all(np.all(np.diff(group_codes) > 0) for group_codes in codes)
        assert np.all(np.diff([group_codes[0] for group_codes in codes]) > 0)
        # The merged pair of groups has the best fit
        pairs = list(itertools.combinations(range(len(groups)), 2))
        merged_pairs = [
            pair for pair in pairs if _merge(groups, *pair) == merged_alphabet.groups
        ]
        assert len(merged_pairs) == 1
        assert fit(groups, *merged_pairs[0]) == pytest.approx(
            max(fit(groups, *pair) for pair in pairs), abs=1e-12
        )


@pytest.mark.parametrize("n_best", [1, 4])
def test_from_matrix_entropy(matrix, n_best):
    """
    The alphabet found by the entropy method should have the same mutual
    information as the best alphabet of a trivial implementation of the
    search: For each number of groups it retains the best alphabets among all
    merges of the alphabets retained for one group more.
    If only one alphabet is retained, the alphabet should be the one of the
    mutual information method.
    """
    _, background, joint = implied_probabilities(matrix)

    def mutual_information(groups):
        return _mutual_information(groups, background, joint)

    retained = [seq.ProteinSequence.alphabet_unambiguous.get_symbols()]
    for n_groups in range(19, 0, -1):
        candidates = {
            _merge(groups, i, j)
            for groups in retained
            for i, j in itertools.combinations(range(len(groups)), 2)
        }
        retained = sorted(candidates, key=mutual_information, reverse=True)[:n_best]
        if n_groups % 5 != 0:
            # Test only a subset of the group numbers to save time
            continue

        alphabet = seq.ReducedAlphabet.from_matrix(
            matrix, n_groups, "entropy", n_best=n_best
        )

        assert mutual_information(alphabet.groups) == pytest.approx(
            mutual_information(retained[0]), abs=1e-12
        )
        if n_best == 1:
            assert alphabet == seq.ReducedAlphabet.from_matrix(
                matrix, n_groups, "mutual_information"
            )


@pytest.mark.parametrize(
    ["method", "n_groups", "reduction"],
    [
        # The last two merges of Linclust are not reproducible
        ("mutual_information", 14, seq.ReducedAlphabet.Reduction.LINCLUST_12),
        ("entropy", 14, seq.ReducedAlphabet.Reduction.SE_B_14),
        ("entropy", 6, seq.ReducedAlphabet.Reduction.SE_B_6),
    ],
)
def test_from_matrix_published(method, n_groups, reduction):
    """
    The alphabets clustered from BLOSUM62 should reproduce published
    alphabets, that were derived from this matrix with the same method:
    Each group should be part of a group of the published alphabet, which
    means equal alphabets if the number of groups is the same.
    Only the cases are tested, where the integer scores of the matrix are
    sufficiently precise.
    """
    alphabet = seq.ProteinSequence.alphabet_ambiguous
    matrix = align.SubstitutionMatrix(alphabet, alphabet, "BLOSUM62")
    published_groups = seq.ReducedAlphabet(reduction).groups

    groups = seq.ReducedAlphabet.from_matrix(matrix, n_groups, method).groups

    assert len(groups) == n_groups
    for group in groups:
        assert any(set(group) <= set(published) for published in published_groups)


def _merge(groups, i, j):
    """
    Merge two groups of amino acids, keeping the order of the groups and
    of the amino acids within a group.
    """
    symbols = seq.ProteinSequence.alphabet_unambiguous.get_symbols()
    merged_groups = list(groups)
    merged_groups[i] = "".join(sorted(groups[i] + groups[j], key=symbols.index))
    del merged_groups[j]
    return tuple(merged_groups)


def _mutual_information(groups, background, joint):
    """
    Get the mutual information between the aligned symbols of a reduced
    alphabet from the summed probabilities of each group.
    """
    canonical_alphabet = seq.ProteinSequence.alphabet_unambiguous
    group_index = np.zeros(len(canonical_alphabet), dtype=int)
    for index, group in enumerate(groups):
        group_index[canonical_alphabet.encode_multiple(group)] = index
    group_joint = np.zeros((len(groups), len(groups)))
    np.add.at(group_joint, (group_index[:, np.newaxis], group_index), joint)
    group_background = np.bincount(group_index, weights=background)
    return np.sum(
        group_joint * np.log(group_joint / np.outer(group_background, group_background))
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_groups": 0},
        {"n_groups": 21},
        {"n_groups": 10, "method": "distance"},
        {"n_groups": 10, "method": "correlation", "linkage": "ward"},
        {"n_groups": 10, "method": "entropy", "n_best": 0},
        # The matrix misses amino acids
        {"n_groups": 10, "matrix": align.SubstitutionMatrix.std_nucleotide_matrix()},
        # The matrix is not symmetric
        {
            "n_groups": 10,
            "matrix": seq.ReducedAlphabet(
                seq.ReducedAlphabet.Reduction.MURPHY_10
            ).reduce_matrix(
                align.SubstitutionMatrix.std_protein_matrix(), rectangular=True
            ),
        },
        # The matrices imply no probabilities
        {
            "n_groups": 10,
            "matrix": align.SubstitutionMatrix(
                seq.ProteinSequence.alphabet_unambiguous,
                seq.ProteinSequence.alphabet_unambiguous,
                -np.ones((20, 20), dtype=int),
            ),
        },
        {
            "n_groups": 10,
            "matrix": align.SubstitutionMatrix(
                seq.ProteinSequence.alphabet_unambiguous,
                seq.ProteinSequence.alphabet_unambiguous,
                np.ones((20, 20), dtype=int),
            ),
        },
    ],
)
def test_reduced_alphabet_from_matrix_invalid(kwargs):
    """
    Invalid parameters and substitution matrices that imply no amino acid
    probabilities are rejected.
    """
    kwargs = {"matrix": align.SubstitutionMatrix.std_protein_matrix()} | kwargs
    with pytest.raises(ValueError):
        seq.ReducedAlphabet.from_matrix(**kwargs)
