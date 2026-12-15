import time

from dexter_server.config import MODEL_NAME, PLAY_NUMBERS
from tests.support import jpeg
from vla_protocol import messages as thin

PLAY = PLAY_NUMBERS
MODEL = MODEL_NAME
DISPLAY = thin.Rect(0, 0, 1512, 982)
NATIVE = thin.Rect(100, 50, 960, 512)
CONFIG = thin.ConfigMessage("9.9.9", thin.Platform.MACOS)
FRAMES = 12
STILL = (0.1, 0.2, 0.0, 0.0, 0.0)


class Client:
    def __init__(self, ws):
        self.ws = ws

    def send(self, message: thin.Message) -> None:
        self.ws.send(thin.encode(message))

    def receive(self, kind: type | None = None) -> thin.Message:
        message = thin.decode(self.ws.recv(timeout=10))
        if kind is not None:
            assert kind is type(message), message
        return message

    def view(self, wanted: thin.Rect, display: thin.Rect = DISPLAY) -> thin.Message:
        self.send(thin.ViewMessage(display, wanted))
        return self.receive()

    def ready(
        self, wanted: thin.Rect = NATIVE, config: thin.ConfigMessage = CONFIG
    ) -> thin.Rect:
        self.send(config)
        self.receive(thin.ServerConfigMessage)
        capture = self.view(wanted).capture
        self.warm_up(capture)
        self.begin("s1")
        return capture

    def warm_up(self, capture: thin.Rect) -> None:
        self.send(thin.WarmupMessage(jpeg(hw=(capture.h, capture.w))))
        self.receive(thin.SignalMessage)

    def begin(self, session_id: str) -> None:
        self.send(thin.SessionMessage(thin.MessageType.SESSION_BEGIN, session_id))
        self.receive(thin.SessionMessage)

    def play(self, capture: thin.Rect, state=STILL, first=0) -> thin.ActionsMessage:
        actions = []
        for frame_id in range(first, first + FRAMES):
            image = jpeg(frame_id % 250, (capture.h, capture.w))
            self.send(
                thin.ObsMessage("s1", image, state, frame_id, frame_id / 30, True)
            )
            while not isinstance(message := self.receive(), thin.ObsAckMessage):
                actions.append(message)
            time.sleep(1 / 30)
        return actions[0] if actions else self.receive(thin.ActionsMessage)
