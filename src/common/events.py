import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

@dataclass
class Event:
    type: str
    payload: dict
    ts: float = field(default_factory=time.time)

class EventBus:
    def __init__(self):
        self._handlers = defaultdict(list)
        self._queue = deque()

    def subscribe(self, event_type, handler):
        self._handlers[event_type].append(handler)

    def publish(self, event_type, **payload):
        self._queue.append(Event(event_type, payload))

    def drain(self):
        """Process all queued events (handlers may publish more)."""
        while self._queue:
            ev = self._queue.popleft()
            for h in self._handlers[ev.type]:
                h(ev)
