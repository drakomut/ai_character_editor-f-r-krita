from krita import Extension, DockWidget, DockWidgetFactory, DockWidgetFactoryBase, Krita
from .character_ui import CharacterEditorDock


class CharacterEditorExtension(Extension):
    def __init__(self, parent):
        super().__init__(parent)

    def setup(self):
        pass

    def createActions(self, window):
        action = window.createAction(
            "open_character_editor",
            "Open AI Character Editor",
            "tools/scripts"
        )


class CharacterEditorDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Character Editor")
        self.ui = CharacterEditorDock()
        self.setWidget(self.ui)

    def canvasChanged(self, canvas):
        pass


app = Krita.instance()
app.addExtension(CharacterEditorExtension(app))
Krita.instance().addDockWidgetFactory(
    DockWidgetFactory(
        "ai_character_editor",
        DockWidgetFactoryBase.DockRight,
        CharacterEditorDocker
    )
)
