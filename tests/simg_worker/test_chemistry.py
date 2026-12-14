import pytest

from simg_worker.chemistry import ChemistryConfig, UnsupportedInput, prepare_smiles


def test_prepare_smiles_is_deterministic_and_includes_explicit_hydrogens():
    first = prepare_smiles("CC(=O)NC1=CC=C(C=C1)O")
    second = prepare_smiles("CC(=O)NC1=CC=C(C=C1)O")

    assert first.canonical_smiles == "CC(=O)Nc1ccc(O)cc1"
    assert len(first.symbols) > 11
    assert first.symbols == second.symbols
    assert first.connectivity == second.connectivity
    assert [tuple(round(value, 5) for value in xyz) for xyz in first.coordinates] == [
        tuple(round(value, 5) for value in xyz) for xyz in second.coordinates
    ]
    assert first.geometry_method.startswith("ETKDGv3")


def test_prepare_smiles_kekulizes_aromatic_connectivity():
    prepared = prepare_smiles("c1ccccc1")

    assert prepared.connectivity
    assert {order for _, _, order in prepared.connectivity} <= {1, 2, 3, 4}
    assert 2 in {order for _, _, order in prepared.connectivity}


@pytest.mark.parametrize(
    ("smiles", "code"),
    [
        ("not-a-smiles", "invalid_smiles"),
        ("CC.[Na+]", "multiple_components"),
        ("[NH4+]", "charged_molecule"),
        ("[CH3]", "radical_molecule"),
        ("[Xe]", "unsupported_element"),
    ],
)
def test_prepare_smiles_classifies_unsupported_inputs(smiles, code):
    with pytest.raises(UnsupportedInput) as raised:
        prepare_smiles(smiles)

    assert raised.value.code == code


def test_prepare_smiles_rejects_large_molecules_before_embedding():
    config = ChemistryConfig(max_heavy_atoms=5, max_atoms=50)

    with pytest.raises(UnsupportedInput) as raised:
        prepare_smiles("CCCCCC", config)

    assert raised.value.code == "molecule_too_large"


def test_prepare_smiles_provides_2d_layout_for_every_atom():
    prepared = prepare_smiles("CCO")

    assert len(prepared.layout) == len(prepared.symbols)
    assert all(len(point) == 2 for point in prepared.layout)
