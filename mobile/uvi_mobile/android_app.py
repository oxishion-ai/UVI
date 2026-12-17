"""Android shell: editor and Shion are separate screens, with no desktop changes."""
from pathlib import Path
from threading import Thread

from kivy.animation import Animation
from kivy.clock import Clock
from kivy.core.text import Label as CoreLabel
from kivy.core.window import Window
from kivy.graphics import Color, Rectangle, RoundedRectangle
from kivy.metrics import dp
from kivy.properties import NumericProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.stencilview import StencilView
from kivy.uix.textinput import TextInput

from .app import UVIMobileApp, _fond
from .shion_backend import AssistantError, MobileShion
from .theme import T, rgba

ICON = str(Path(__file__).with_name("assets") / "shion.png")


def label(texte="", taille=14, couleur=None, **options):
    options.setdefault("halign", "left")
    options.setdefault("valign", "middle")
    w = Label(text=texte, font_size=f"{taille}sp", color=rgba(couleur or T.TEXTE),
              markup=False, **options)
    w.bind(size=lambda o, v: setattr(o, "text_size", v))
    return w


class Pill(Button):
    def __init__(self, texte, action, *, strong=False, **kwargs):
        super().__init__(text=texte, font_size="14sp", bold=strong, background_normal="",
                         background_down="", background_color=(0, 0, 0, 0),
                         color=rgba("#FFFFFF" if strong else T.TEXTE), **kwargs)
        with self.canvas.before:
            self.ink = Color(*rgba(T.BLEU if strong else T.SURVOL))
            self.rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(14)])
        self.bind(pos=self._geometry, size=self._geometry)
        self.bind(on_release=lambda _button: action())

    def _geometry(self, *args):
        self.rect.pos, self.rect.size = self.pos, self.size


class Avatar(BoxLayout):
    """Breathing/pulse animation, stopped whenever the Shion tab is hidden."""
    phase = NumericProperty(0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Relative view coordinates; no layout reflows or image reload on a frame.
        with self.canvas:
            Color(1, 1, 1, 1)
            self.picture = Rectangle(source=ICON)
        self.bind(pos=self._geometry, size=self._geometry, phase=self._geometry)
        self._geometry()

    def _geometry(self, *args):
        limit = min(self.width, self.height)
        side = limit * (0.86 + 0.12 * self.phase)
        self.picture.size = side, side
        self.picture.pos = self.center_x - side / 2, self.center_y - side / 2 + dp(2) * self.phase

    def animate(self, visible, busy=False):
        Animation.cancel_all(self, "phase")
        self.phase = 0
        if visible:
            duration = 0.48 if busy else 1.65
            breath = (Animation(phase=1, duration=duration, t="in_out_sine")
                      + Animation(phase=0, duration=duration, t="in_out_sine"))
            breath.repeat = True
            breath.start(self)


class Gutter(StencilView):
    """Only paint visible line numbers. @UVI is never counted."""
    def __init__(self, editor, **kwargs):
        super().__init__(size_hint_x=None, width=dp(36), **kwargs)
        self.editor = editor
        self._refresh = Clock.create_trigger(self._paint, 0)
        self._digits = {}
        for element in (self, editor):
            element.bind(pos=self._refresh, size=self._refresh)
        editor.bind(scroll_y=self._refresh, text=self._refresh, line_height=self._refresh)
        self._refresh()

    def _paint(self, _dt):
        editor = self.editor
        pitch = max(1, editor.line_height + editor.line_spacing)
        n = len(editor._lines)
        offset = 1 if editor.text.partition("\n")[0].strip() == "@UVI" else 0
        first = max(0, int(editor.scroll_y / pitch) - 1)
        last = min(n, first + int(self.height / pitch) + 3)
        top = self.top - editor.padding[1] + editor.scroll_y
        self.canvas.clear()
        if len(self._digits) > 400:
            self._digits.clear()
        with self.canvas:
            Color(*rgba(T.PANNEAU_HAUT))
            Rectangle(pos=self.pos, size=self.size)
            Color(*rgba(T.TEXTE_FAIBLE))
            for idx in range(max(first, offset), last):
                v = str(idx + 1 - offset)
                if v not in self._digits:
                    digit = CoreLabel(text=v, font_size=dp(11))
                    digit.refresh()
                    self._digits[v] = digit.texture
                tex = self._digits[v]
                y = top - idx * pitch - (pitch + tex.height) / 2
                Rectangle(texture=tex, pos=(self.right - tex.width - dp(7), y), size=tex.size)


class UVIAndroidApp(UVIMobileApp):
    def build(self):
        self._active_tab = "atelier"
        self._workspace = "editeur"
        self._ready_shell = False
        self._busy_shion = False
        self._attached = None
        self._turns = 0
        self._close_shion = False
        self.assistant = MobileShion()
        from .shion_voice import ShionVoice
        self.voice = ShionVoice()
        Window.softinput_mode = "resize"
        root = super().build()
        root.remove_widget(self._bottom)
        root.add_widget(self._workspace_actions())
        root.add_widget(self._bottom)
        self.zone.orientation = "vertical"
        self.editeur.do_wrap = False
        self.editeur.padding = [dp(12), dp(12)]
        self.editeur.font_size = "15sp"
        self._content = BoxLayout(orientation="vertical")
        self._file_label = label("Brouillon", 14, T.TEXTE_FAIBLE, size_hint_y=None,
                                 height=dp(34), padding=(dp(12), 0))
        self._content.add_widget(self._file_label)
        editor_line = BoxLayout()
        editor_line.add_widget(Gutter(self.editeur))
        if self.editeur.parent:
            self.editeur.parent.remove_widget(self.editeur)
        editor_line.add_widget(self.editeur)
        self._content.add_widget(editor_line)
        self._chat = self._build_chat()
        self._ready_shell = True
        self._afficher("editeur")
        return root

    def _construire_barre_haut(self):
        bar = BoxLayout(size_hint_y=None, height=dp(54), padding=(dp(12), dp(5)), spacing=dp(7))
        _fond(bar, T.PANNEAU_HAUT)
        self._title = label("Atelier", 22, T.TEXTE_FORT, bold=True)
        self._files = Pill("Fichiers", lambda: self._afficher("fichiers"),
                           size_hint_x=None, width=dp(72))
        self._more = Pill("Menu", self._ouvrir_menu, size_hint_x=None, width=dp(57))
        self._new_chat = Pill("Nouveau", self._reset_chat, size_hint_x=None, width=dp(82))
        bar.add_widget(self._title)
        bar.add_widget(self._files)
        bar.add_widget(self._more)
        self._header = bar
        return bar

    def _construire_onglets(self):
        self._bottom = BoxLayout(size_hint_y=None, height=dp(58),
                                 padding=(dp(10), dp(7)), spacing=dp(8))
        _fond(self._bottom, T.PANNEAU_HAUT)
        self._atelier_btn = Pill("Atelier", lambda: self._switch("atelier"))
        right = BoxLayout()
        self._shion_btn = Pill("Shion", lambda: self._switch("shion"))
        self._shion_btn.padding = (dp(18), 0)
        right.add_widget(self._shion_btn)
        # Render the logo inside the button so taps on icon also switch tabs.
        with self._shion_btn.canvas.after:
            Color(1, 1, 1, 1)
            icon = Rectangle(source=ICON)
        def place_icon(*args):
            b = self._shion_btn
            side = dp(20)
            icon.pos, icon.size = (b.center_x - dp(48), b.center_y - side / 2), (side, side)
        self._shion_btn.bind(pos=place_icon, size=place_icon)
        right.spacing = 0
        self._bottom.add_widget(self._atelier_btn)
        self._bottom.add_widget(right)
        self._boutons_onglet = {}
        return self._bottom

    def _workspace_actions(self):
        self._toolbar = BoxLayout(size_hint_y=None, height=dp(53),
                                  padding=(dp(10), dp(5)), spacing=dp(8))
        _fond(self._toolbar, T.PANNEAU_HAUT)
        self._console_btn = Pill("Console", self._toggle_console)
        self.btn_executer = Pill("Exécuter", self.basculer_execution, strong=True)
        self.btn_vm = Pill("Exécuter avec la VM", lambda: self.executer(vm=True))
        self._toolbar.add_widget(self._console_btn)
        self._toolbar.add_widget(self.btn_executer)
        return self._toolbar

    def _mode_execution(self, en_cours):
        self.btn_executer.text = "Arrêter" if en_cours else "Exécuter"
        self.btn_executer.ink.rgba = rgba(T.ROUGE if en_cours else T.BLEU)
        self.btn_vm.disabled = en_cours

    def _toggle_console(self):
        self._afficher("editeur" if self._workspace == "console" else "console")

    def _ouvrir_menu(self):
        actions = BoxLayout(orientation="vertical", padding=dp(14), spacing=dp(7))
        popup = Popup(title="Atelier", content=actions,
                      size_hint=(0.86, None), height=dp(320),
                      background_color=rgba(T.PANNEAU_HAUT), title_color=rgba(T.TEXTE))
        for title, action in (
            ("Revenir à l’éditeur", lambda: self._afficher("editeur")),
            ("Enregistrer", self.sauvegarder),
            ("Canevas et contrôles", lambda: self._afficher("canevas")),
            ("Exécuter avec la VM", lambda: self.executer(vm=True)),
            ("Joindre le script à Shion", self._attach_current),
        ):
            def run(callback=action):
                popup.dismiss()
                callback()
            b = Pill(title, run)
            if title == "Exécuter avec la VM":
                b.disabled = self.btn_vm.disabled
            actions.add_widget(b)
        popup.open()

    def _afficher(self, cle):
        if not self._ready_shell:
            return super()._afficher(cle)
        if cle not in self._vues:
            return
        self._workspace = self._onglet_actif = cle
        self._switch("atelier")

    def _switch(self, tab):
        if self._active_tab == "shion" and tab != "shion":
            self._input.focus = False
            self._stop_voice()
        if tab == "shion":
            self.editeur.focus = False
        self._active_tab = tab
        is_chat = tab == "shion"
        self.zone.clear_widgets()
        self._header.clear_widgets()
        self._title.text = "Shion" if is_chat else "Atelier"
        self._header.add_widget(self._title)
        if is_chat:
            self._header.add_widget(self._new_chat)
            self.zone.add_widget(self._chat)
        else:
            self._header.add_widget(self._files)
            self._header.add_widget(self._more)
            self._file_label.text = self.fichier_courant or "Brouillon"
            if self._workspace in ("console", "editeur"):
                self.zone.add_widget(self._content)
                if self._workspace == "console":
                    self.console.size_hint_y = 0.44
                    self.zone.add_widget(self.console)
            else:
                self.zone.add_widget(self._vues[self._workspace])
        self._console_btn.text = "Masquer la console" if self._workspace == "console" else "Console"
        self._toolbar.height = 0 if is_chat else dp(53)
        self._toolbar.opacity = self.barre_etat.opacity = 0 if is_chat else 1
        self._toolbar.disabled = is_chat
        self.barre_etat.height = 0 if is_chat else dp(24)
        self._atelier_btn.ink.rgba = rgba(T.PANNEAU_HAUT if is_chat else T.SURVOL)
        self._shion_btn.ink.rgba = rgba(T.SURVOL if is_chat else T.PANNEAU_HAUT)
        self._avatar.animate(is_chat, self._busy_shion)

    def sauvegarder(self):
        super().sauvegarder()
        self._file_label.text = self.fichier_courant or "Brouillon"

    def _build_chat(self):
        chat = BoxLayout(orientation="vertical", padding=(dp(12), dp(5)), spacing=dp(8))
        banner = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(8))
        self._avatar = Avatar(size_hint_x=None, width=dp(46))
        banner.add_widget(self._avatar)
        self._model_status = label(self.assistant.status_text, 12, T.TEXTE_FAIBLE)
        banner.add_widget(self._model_status)
        chat.add_widget(banner)
        self._model_toggle = Pill("Activer le modèle expérimental", self._toggle_model,
                                  size_hint_y=None, height=dp(44))
        if self.assistant.model_available:
            chat.add_widget(self._model_toggle)
        self._scroll = ScrollView(do_scroll_x=False)
        self._messages = BoxLayout(orientation="vertical", spacing=dp(8), size_hint_y=None,
                                   padding=(dp(2), dp(3)))
        self._messages.bind(minimum_height=self._messages.setter("height"))
        self._scroll.add_widget(self._messages)
        chat.add_widget(self._scroll)
        self._attachment = Pill("Joindre le script ouvert", self._toggle_attachment,
                                size_hint_y=None, height=dp(45))
        chat.add_widget(self._attachment)
        composer = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        self._input = TextInput(multiline=False, hint_text="Écrire à Shion",
                                background_color=rgba(T.CHAMP), foreground_color=rgba(T.TEXTE),
                                cursor_color=rgba(T.CYAN), padding=(dp(10), dp(12)))
        self._input.bind(on_text_validate=lambda _w: self._send_shion())
        composer.add_widget(self._input)
        self._mic = Pill("Micro", self._dictate, size_hint_x=None, width=dp(57))
        self._listening = False
        composer.add_widget(self._mic)
        self._send_btn = Pill("Envoyer", self._send_shion, strong=True, size_hint_x=None, width=dp(73))
        composer.add_widget(self._send_btn)
        chat.add_widget(composer)
        return chat

    def _toggle_model(self):
        self._turns += 1  # Discard any result from a mode that has since been changed.
        try:
            self.assistant.set_enabled(not self.assistant.enabled)
        except AssistantError as exc:
            self._add_message("Shion", str(exc), error=True)
        self._model_status.text = self.assistant.status_text
        self._model_toggle.text = ("Désactiver le modèle" if self.assistant.enabled
                                   else "Activer le modèle expérimental")

    def _toggle_attachment(self):
        if self._attached is None:
            self._attach_current()
        else:
            self._attached = None
            self._attachment.text = "Joindre le script ouvert"

    def _attach_current(self):
        if len(self.editeur.text) > 24_000:
            self._switch("shion")
            self._add_message("Shion", "Le script dépasse 24 000 caractères.", error=True)
            return
        self._attached = self.editeur.text
        nom = self.fichier_courant or "Brouillon"
        self._attachment.text = f"Joint : {nom[:30]} · retirer"
        self._switch("shion")

    def _add_message(self, author, text, error=False):
        row = BoxLayout(orientation="vertical", spacing=dp(2), padding=(dp(10), dp(5)),
                        size_hint_y=None)
        row.bind(minimum_height=row.setter("height"))
        _fond(row, T.PANNEAU if author == "Toi" else T.CHAMP)
        row.add_widget(label(author, 12, T.TEXTE_FAIBLE, bold=True, size_hint_y=None, height=dp(22)))
        body = Label(text=text, markup=False, halign="left", valign="top", font_size="15sp",
                     color=rgba(T.ROUGE if error else T.TEXTE), size_hint_y=None)
        body.bind(width=lambda w, v: setattr(w, "text_size", (v, None)),
                  texture_size=lambda w, v: setattr(w, "height", max(dp(20), v[1] + dp(4))))
        row.add_widget(body)
        if author == "Shion" and not error:
            row.add_widget(Pill("Écouter", lambda: self.voice.speak(text, self._voice_error),
                                size_hint_y=None, height=dp(44), size_hint_x=None, width=dp(88)))
        self._messages.add_widget(row)
        if len(self._messages.children) > 30:
            self._messages.remove_widget(self._messages.children[-1])
        Clock.schedule_once(lambda _dt: setattr(self._scroll, "scroll_y", 0), 0)

    def _reset_chat(self):
        self._turns += 1
        self.assistant.reset_history()
        self._stop_voice()
        self._messages.clear_widgets()
        self._attached = None
        self._attachment.text = "Joindre le script ouvert"
        self._input.text = ""
        # Keep the existing worker in flight, but discard its reply.
        self._avatar.animate(True, self._busy_shion)

    def _send_shion(self):
        question = self._input.text.strip()
        if not question or self._busy_shion:
            return
        if len(question) > 10_000:
            self._add_message("Shion", "Le message dépasse 10 000 caractères.", error=True)
            return
        self._input.text = ""
        self._input.focus = False
        source = self._attached
        self._attached = None
        self._attachment.text = "Joindre le script ouvert"
        self._add_message("Toi", question + ("\n[Script joint]" if source is not None else ""))
        self._busy_shion = self._send_btn.disabled = True
        self._avatar.animate(True, busy=True)
        generation = self._turns

        def worker():
            try:
                reply, denied = self.assistant.complete(question, source=source), False
            except AssistantError as exc:
                reply, denied = str(exc), True
            except Exception:
                reply, denied = "Analyse indisponible pour ce script.", True
            Clock.schedule_once(lambda _dt: self._show_reply(generation, reply, denied), 0)
        Thread(target=worker, daemon=True).start()

    def _show_reply(self, generation, reply, denied):
        if self._close_shion:
            return
        self._busy_shion = self._send_btn.disabled = False
        self._avatar.animate(self._active_tab == "shion")
        if generation == self._turns:
            self._add_message("Shion", reply, error=denied)

    def _stop_voice(self):
        self.voice.stop()
        self._listening = False
        self._mic.text = "Micro"

    def _dictate(self):
        if self._listening:
            self._stop_voice()
            return
        turn = self._turns
        self._listening = True
        self._mic.text = "Stop"

        def receive(text):
            self._stop_voice()
            if turn == self._turns and self._active_tab == "shion" and not self._close_shion:
                self._input.text = (self._input.text + " " + text).strip()[:10_000]

        def failure(text):
            self._stop_voice()
            self._voice_error(text)

        self.voice.dictate(receive, failure)

    def _voice_error(self, text):
        if self._active_tab == "shion" and not self._close_shion:
            self._add_message("Shion", text, error=True)

    def on_pause(self):
        if hasattr(self, "_avatar"):
            self._avatar.animate(False)
            self._stop_voice()
        return super().on_pause()

    def on_resume(self):
        self._avatar.animate(self._active_tab == "shion", self._busy_shion)

    def on_stop(self):
        self._close_shion = True
        self._avatar.animate(False)
        self.voice.close()
        # A pending decode may take several seconds; never block Android's UI.
        Thread(target=self.assistant.close, daemon=True).start()
