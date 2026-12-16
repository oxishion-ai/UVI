"""Small syntax tests for the experimental layout layer, without Torch."""
import pytest

from shion_native.data import run_pure
from shion_native.layout import Layout, MARGINS, opens_block, pack_layout, unpack_layout


def test_nested_roundtrip_only_changes_representation():
    source = '@UVI\ncompte = 0\n% 2 ->\n    % 3 ->\n        compte = compte + 1\n! compte'
    encoded = pack_layout(source)
    assert 'UVIMARGIN2compte' in encoded
    assert unpack_layout(encoded) == source
    assert run_pure(unpack_layout(encoded)).output == [6]


def test_margin_guide_only_allows_valid_depth_transitions():
    guide = Layout()
    assert tuple(guide.margins()) == (0,)
    guide.put_margin(0)
    guide.content('% 2 ->')
    guide.newline(''.join)
    assert tuple(guide.margins()) == (1,)
    guide.put_margin(1)
    guide.content('! 4')
    guide.newline(''.join)
    assert tuple(guide.margins()) == (0, 1)
    guide.put_margin(0)
    guide.content('~ 1 ->')
    guide.newline(''.join)
    assert tuple(guide.margins()) == (1,)


def test_wrong_whitespace_is_rejected_not_silently_normalized():
    with pytest.raises(ValueError):
        pack_layout('@UVI\n% 1 ->\n  ! 5')
    assert not opens_block('TAB.PUSH t -> 1')
    assert not opens_block('! "->"')
    assert opens_block('DEF calcul(x) ->')
    assert len(MARGINS) == 9
