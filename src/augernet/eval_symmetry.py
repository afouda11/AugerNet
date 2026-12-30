# atom_idx (xyz order) of the carbons scored in each evaluation molecule:
# one per symmetry-equivalent site, from RDKit CanonicalRankAtoms.
EVAL_UNIQUE_CARBONS = {
    'acetaldehyde': (0, 1),    'acetone': (0, 2),
    'acetylene': (0,),         'benzene': (0,),
    'butane': (0, 2),          'cyclobutane': (2,),
    'cyclopropane': (0,),      'ethane': (0,),
    'ethylene': (0,),          'formaldehyde': (1,),
    'formamide': (0,),         'methane': (0,),
    'oxazole': (1, 3, 4),      'propane': (0, 1),
    'pyrimidine': (0, 1, 2),   'tetrafluoromethane': (0,),
}


def unique_carbon_mask(mol_names, atom_idx):
    """True for each symmetry-unique carbon; None if a molecule is not listed."""
    if not set(mol_names) <= set(EVAL_UNIQUE_CARBONS):
        return None
    return [int(a) in EVAL_UNIQUE_CARBONS[m] for m, a in zip(mol_names, atom_idx)]