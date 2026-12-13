import numpy as np
import pytest

from avito_5090.build_tiers import select_tiers


def test_ties_do_not_split_and_no_overlap():
    cut, (miss, low) = select_tiers(np.array([.4, .2, 0., .2, .8, .9, .2]))
    assert cut == .2
    assert np.flatnonzero(miss).tolist() == [2]
    assert np.flatnonzero(low).tolist() == [1, 3, 6]
    assert not (miss & low).any()


def test_only_missed_and_invalid():
    cut, (miss, low) = select_tiers(np.zeros(3))
    assert cut == 0 and miss.all() and not low.any()
    with pytest.raises(ValueError):
        select_tiers(np.array([np.nan]))
