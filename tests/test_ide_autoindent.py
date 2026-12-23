"""Auto-indentation du Text de l'IDE de bureau, sans fenêtre ni modèle."""
import re

import pytest
from conftest import U


@pytest.mark.parametrize("line,width", [
    ('DEF calc(n) ->', 4),
    ('    ~ n > 0 ->', 8),
    ('    || ->', 8),
    ('        % 3 ->', 12),
    ('        %% n > 0 ->', 12),
    ('MODULE "foo.uvi" ->', 4),
    ('    DEF calc(n) ->  # commentaire', 8),
    ('    ~ "#" == "->" -> # suite', 8),
    (r'    ~ "a\"#" == "b" -> # commentaire', 8),
    ("    ~ '#' == '->' -> # commentaire", 8),
    ('    DEF calc(n) # ->', 4),
    ('    # DEF calc(n) ->', 4),
    ('    ~ "chaine ->', 4),
    ('    ~ "chaine ->"', 4),
    ('    CALL calc(2) -> r', 4),
    ('    CALL calc(2) ->', 4),
    ('    TAB.GET t -> 0 -> x', 4),
    ('    TAB.GET t ->', 4),
    ('    MODULE "foo.uvi" -> foo', 4),
    ('    DEF calc(n) -> ! n', 4),
    ('    DEFICIT ->', 4),
    ('    ||| ->', 4),
    ('    ! "DEF calc(n) ->"', 4),
    ('    ', 4),
    ('', 0),
])
def test_entrant_au_bout_de_ligne(line, width):
    assert U._editor_next_indent(line, line) == ' ' * width


def test_entree_au_milieu_de_ligne():
    assert U._editor_next_indent('    DEF f(n) ->', '    DEF f(') == ' ' * 4
    assert U._editor_next_indent('    DEF f(n) -> ! n', '    DEF f(n) ->') == ' ' * 4
    assert U._editor_next_indent('    DEF f(n) -> # suite', '    DEF f(n) ->') == ' ' * 8
    assert U._editor_next_indent('    ! n', '  ') == ' ' * 2


@pytest.mark.parametrize("prefix,width", [
    ('', 0), (' ', 1), ('  ', 2), ('    ', 4), ('      ', 2),
    ('        ', 4), ('         ', 1), ('   x ', 0), ('\t ', 0),
])
def test_backspace_palier(prefix, width):
    assert U._editor_backspace_width(prefix) == width


class FakeWidget:
    """Double fidèle au sous-ensemble d'indices/liaisons Tk Text utilisé ici."""
    def __init__(self, _master=None, **options):
        self.options = dict(state='normal', autoseparators=True, **{})
        self.options.update(options)
        self.bindings = {}
        self.text = ''
        self.cursor = 0
        self.selection = None
        self.separators = 0

    def config(self, **options):
        self.options.update(options)

    def cget(self, key):
        return self.options[key]

    def bind(self, event, handler, add=None):
        self.bindings[event] = handler

    def pack(self, **_):
        pass

    def set(self, *_):
        pass

    def xview(self, *_):
        pass

    def see(self, _):
        pass

    def edit_separator(self):
        self.separators += 1

    def tag_ranges(self, tag):
        assert tag == 'sel'
        return self.selection or ()

    def _index(self, index):
        start = self.text.rfind('\n', 0, self.cursor) + 1
        end = self.text.find('\n', self.cursor)
        end = len(self.text) if end < 0 else end
        values = {'insert': self.cursor, 'insert linestart': start, 'insert lineend': end}
        if self.selection:
            values.update({'sel.first': self.selection[0], 'sel.last': self.selection[1]})
        if index in values:
            return values[index]
        match = re.fullmatch(r'(.+?) ([+-]) (\d+) chars', index)
        assert match, f'Indice inattendu {index!r}'
        base, sign, width = match.groups()
        return values[base] + int(width) * (1 if sign == '+' else -1)

    def get(self, start, end):
        return self.text[self._index(start):self._index(end)]

    def compare(self, a, op, b):
        x, y = self._index(a), self._index(b)
        return {'<=': x <= y, '>=': x >= y}[op]

    def insert(self, index, text):
        i = self._index(index)
        self.text = self.text[:i] + text + self.text[i:]
        if i <= self.cursor:
            self.cursor += len(text)

    def delete(self, start, end):
        a, b = self._index(start), self._index(end)
        self.text = self.text[:a] + self.text[b:]
        if self.cursor >= b:
            self.cursor -= b - a
        elif self.cursor >= a:
            self.cursor = a
        if self.selection and a <= self.selection[1] and b >= self.selection[0]:
            self.selection = None

    def load(self, text, cursor=None, selection=None):
        self.text = text
        self.cursor = len(text) if cursor is None else cursor
        self.selection = selection

    def press(self, sequence):
        return self.bindings[sequence](None)


@pytest.fixture
def ide(monkeypatch):
    # Exerce le véritable constructeur qui branche les touches sur tk.Text,
    # mais avec un double du widget : la CI ne requiert ni Tk root ni écran.
    for name in ('Frame', 'Text', 'Scrollbar'):
        monkeypatch.setattr(U.tk, name, FakeWidget)
    instance = U.UVIIDE.__new__(U.UVIIDE)
    instance.workspace = None
    instance._define_tags = lambda: None
    instance._build_editor()
    return instance


def test_entree_tk_avec_commentaire(ide):
    text = '    DEF f(n) -> # corps'
    ide.editor.load(text)
    assert ide.editor.press('<Return>') == 'break'
    assert ide.editor.text == text + '\n' + ' ' * 8
    assert ide.editor.separators == 1


def test_entree_pavé_numérique(ide):
    ide.editor.load('    CALL f(2) -> r')
    assert ide.editor.press('<KP_Enter>') == 'break'
    assert ide.editor.text == '    CALL f(2) -> r\n    '


def test_tab_ne_prend_pas_suggestion(ide):
    ide.current_suggestion = ('MODULE', 'MOD')
    ide.editor.load('MOD')
    assert ide.editor.press('<Tab>') == 'break'
    assert ide.editor.text == 'MOD    '
    assert ide.editor.bindings['<Control-space>'] == ide._insert_suggestion


def test_tab_remplace_selection_et_undo(ide):
    ide.editor.load('abcXYZdef', cursor=6, selection=(3, 6))
    assert ide.editor.press('<Tab>') == 'break'
    assert ide.editor.text == 'abc    def'
    assert ide.editor.separators == 2  # un seul groupe de remplacement Tk
    assert ide.editor.cget('autoseparators') is True


def test_entree_remplace_selection(ide):
    text = '    DEF f(n) -> abc'
    ide.editor.load(text, selection=(len(text)-3, len(text)))
    assert ide.editor.press('<Return>') == 'break'
    assert ide.editor.text == '    DEF f(n) -> \n        '


@pytest.mark.parametrize('sequence', ['<Shift-Tab>', '<ISO_Left_Tab>'])
def test_dedent_ligne_courante_et_alias_linux(ide, sequence):
    text = 'DEF f(n) ->\n        || ->\n    ! n'
    ide.editor.load(text, cursor=text.index('||') + 2)
    assert ide.editor.press(sequence) == 'break'
    assert ide.editor.text == 'DEF f(n) ->\n    || ->\n    ! n'
    assert ide.editor.press(sequence) == 'break'
    assert ide.editor.text == 'DEF f(n) ->\n|| ->\n    ! n'
    assert ide.editor.press(sequence) == 'break'
    assert ide.editor.text == 'DEF f(n) ->\n|| ->\n    ! n'


def test_dedent_retrait_partiel(ide):
    ide.editor.load('  ! 1')
    assert ide.editor.press('<Shift-Tab>') == 'break'
    assert ide.editor.text == '! 1'


def test_backspace_leading_spaces(ide):
    text = '  ! 1\n        ! 2'
    ide.editor.load(text, cursor=text.index('! 2'))
    assert ide.editor.press('<BackSpace>') == 'break'
    assert ide.editor.text == '  ! 1\n    ! 2'
    assert ide.editor.press('<BackSpace>') == 'break'
    assert ide.editor.text == '  ! 1\n! 2'
    assert ide.editor.press('<BackSpace>') is None  # native: jonction de lignes


def test_backspace_partiel_et_comportement_native(ide):
    ide.editor.load('      ! 1', cursor=6)
    assert ide.editor.press('<BackSpace>') == 'break'
    assert ide.editor.text == '    ! 1'
    ide.editor.load('    ! 1')
    assert ide.editor.press('<BackSpace>') is None
    assert ide.editor.text == '    ! 1'
    ide.editor.load('    ! 1', cursor=4, selection=(0, 4))
    assert ide.editor.press('<BackSpace>') is None
    assert ide.editor.text == '    ! 1'


def test_editeur_desactive(ide):
    ide.editor.load('    ! 1', cursor=4)
    ide.editor.config(state='disabled')
    for seq in ('<Return>', '<Tab>', '<Shift-Tab>', '<BackSpace>'):
        ide.editor.press(seq)
    assert ide.editor.text == '    ! 1'
