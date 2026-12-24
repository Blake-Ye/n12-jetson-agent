"""Terminal-only view. The CLI also supports plain text pipes without curses."""

from __future__ import annotations

from collections import deque
import curses
import os
from unicodedata import combining, east_asian_width


# Measure terminal columns rather than Python characters when wrapping wide text.
def cells(text):
    return sum(0 if combining(c) else 2 if east_asian_width(c) in "WF" else 1 for c in text)


def wrap(text, width):
    """Wrap by terminal cells, including CJK, without splitting short words."""
    line = ""
    for word in text.split(" "):
        if line and cells(line) + 1 + cells(word) > width:
            yield line
            line = ""
        if line:
            line += " "
        used = cells(line)
        for c in word:
            size = cells(c)
            if used + size > width:
                yield line
                line, used = "", 0
            line += c
            used += size
    yield line


class Window:
    def __init__(self, screen):
        self.screen = screen
        if hasattr(curses, "set_escdelay") and "ESCDELAY" not in os.environ:
            curses.set_escdelay(150)
        self.history = deque(maxlen=100)
        self.lines = deque(maxlen=500)
        self.offset = 0
        self.style = {"head": curses.A_REVERSE, "user": curses.A_BOLD,
                      "info": curses.A_DIM, "error": curses.A_BOLD, "answer": curses.A_BOLD}
        if curses.has_colors() and "NO_COLOR" not in os.environ:
            try:
                curses.use_default_colors()
                for i, (tag, fg, bg) in enumerate((
                    ("head", 0, 6), ("user", 6, -1), ("answer", 2, -1),
                    ("error", 3, -1), ("info", 4, -1),
                ), 1):
                    curses.init_pair(i, fg, bg)
                    self.style[tag] = curses.color_pair(i) | curses.A_BOLD
            except curses.error:
                pass
        self.style["warning"] = self.style["error"]

    def write(self, tag, text):
        for line in text.splitlines() or [""]:
            self.lines.append((tag, "".join(c for c in line if c.isprintable())))
        self.offset = 0

    def clear(self):
        self.lines.clear()
        self.history.clear()
        self.offset = 0

    # Keep the selection local until Enter; a list index is never a server command.
    def choose_model(self, controller):
        """Selection is local to this menu. Only Enter returns a switch request."""
        s = self.screen
        choices = controller.presets
        index = next((i for i, p in enumerate(choices) if p == controller.active), 0)
        states = [p.state for p in choices]
        digits = ""
        cursor = index
        while True:
            height, width = s.getmaxyx()
            s.erase()
            small = height < 8 or width < 32
            if small:
                s.addnstr(0, 0, "Resize: 32 x 8  |  Esc", max(0, width-1))
            else:
                def put(y, text, style=0):
                    s.addstr(y, 1, next(wrap(text, width-2)), style)

                invalid = digits.startswith("0") or int(digits or 0) > len(choices)
                index = int(digits)-1 if digits and not invalid else cursor
                count = min(len(choices), height-6)
                start = min(max(0, index-count//2), len(choices)-count)
                position = f"{start+1}–{start+count} of {len(choices)}"
                title = "N12  /  Qwen3  ·  Choose a model" if width >= 52 else "Choose a model"
                put(0, f"{title}  {position}", self.style["head"])
                if width >= 61:
                    put(1, "↑↓ Select   PgUp/PgDn Page   Enter Apply   Esc Cancel")
                else:
                    put(1, "↑↓ Pick  Enter OK  Esc Back")
                prompt = f"ID (1–{len(choices)}): {digits or '…'}"
                if invalid:
                    prompt += "  Invalid ID"
                elif width >= 50:
                    prompt += "    Backspace to edit"
                put(2, prompt, self.style["error" if invalid else "info"])
                for i in range(start, start+count):
                    p = choices[i]
                    state = "Active" if p == controller.active else states[i]
                    prefix = f"{'›' if i == index else '·'} {i+1:2} "
                    if state == "Unconfigured":
                        row = prefix + state + "  " + p.key
                    elif width < 42:
                        row = prefix + f"{p.key} {state}"
                    else:
                        row = prefix + f"{p.label:<26}  {state:<7}"
                        if width >= 62:
                            row += "  " + p.key
                    attr = curses.A_REVERSE | curses.A_BOLD if i == index else 0
                    put(i-start+3, row, attr | curses.A_DIM if states[i] else attr)
                target = choices[index]
                if invalid:
                    hint = "Edit ID or use arrow keys."
                elif states[index] == "Unconfigured":
                    hint = "No loading preset for this file."
                elif states[index]:
                    hint = "Weight file not installed."
                elif target == controller.active:
                    hint = "Active model · Enter to return"
                else:
                    hint = "Enter to switch the shared server"
                put(height-3, hint, self.style["user"])
                detail = target.description
                if cells(detail) > width-2:
                    detail = target.label if width < 42 else target.key
                put(height-2, detail)
                s.move(index-start+3, 1)
            s.refresh()
            key = s.get_wch()
            if key in ("\x1b", "q", "Q", "\x04"):
                return None
            if small:
                continue
            if isinstance(key, str) and key in "0123456789":
                # Keep one extra digit so an out-of-range ID cannot apply its prefix.
                if len(digits) <= len(str(len(choices))):
                    digits += key
                continue
            elif key in (curses.KEY_BACKSPACE, "\b", "\x7f"):
                digits = digits[:-1]
                continue
            elif key in ("\n", "\r", curses.KEY_ENTER):
                if not invalid and not states[index]:
                    return None if choices[index] == controller.active else choices[index].key
                continue
            elif key in (curses.KEY_UP, "k"):
                index = (index - 1) % len(choices)
            elif key in (curses.KEY_DOWN, "j"):
                index = (index + 1) % len(choices)
            elif key == curses.KEY_NPAGE:
                index = min(len(choices)-1, index+count)
            elif key == curses.KEY_PPAGE:
                index = max(0, index-count)
            elif key == curses.KEY_HOME:
                index = 0
            elif key == curses.KEY_END:
                index = len(choices)-1
            else:
                continue
            digits = ""
            cursor = index

    # Reflow the transcript to the current window while reserving space for input and status.
    def draw(self, title, text="", cursor=0, busy=""):
        s = self.screen
        height, width = s.getmaxyx()
        s.erase()
        if height < 7 or width < 22:
            s.addnstr(0, 0, "Resize terminal", max(0, width-1))
            s.refresh()
            return

        def put(y, value, tag=""):
            piece = next(wrap(value, width - 2))
            if tag == "head":
                piece += " " * (width - 2 - cells(piece))
            s.addstr(y, 1, piece, self.style.get(tag, 0))

        put(0, " N12  /  " + title, "head")
        put(1, " /help   /tools   /status   /trace   /clear   /quit    PgUp/PgDn", "info")
        rows = [(tag, piece) for tag, line in self.lines for piece in wrap(line, width-4)]
        room = height - 6
        self.offset = min(self.offset, max(0, len(rows)-room))
        end = len(rows) - self.offset
        for i, (tag, line) in enumerate(rows[max(0, end-room):end]):
            s.addstr(i+2, 2, line, self.style.get(tag, 0))
        put(height-4, "─" * (width-2), "info")
        if busy:
            put(height-3, "  " + busy, "user")
        else:
            before = text[:cursor]
            while cells(before) > width - 10:
                before = before[1:]
            rest = text[cursor:cursor + width]
            while cells(before + rest) > width - 8:
                rest = rest[:-1]
            s.addstr(height-3, 2, "› ", self.style["user"])
            s.addstr(height-3, 4, before + rest)
            hint = "PgDn to return to latest" if self.offset else "Enter Send   ↑↓ History   Ctrl+U Clear input   Ctrl+D Exit"
            put(height-2, " " + hint, "info")
            s.move(height-3, 4 + cells(before))
        s.refresh()

    # Handle editing and navigation in the terminal; return only submitted text to the session.
    def read(self, title):
        pos = len(self.history)
        text = draft = ""
        cursor = 0
        while True:
            self.draw(title, text, cursor)
            k = self.screen.get_wch()
            if k in ("\n", "\r", curses.KEY_ENTER):
                if text.strip() and (not self.history or self.history[-1] != text):
                    self.history.append(text)
                return text
            if k == "\x04" and not text:
                raise EOFError
            if k in (curses.KEY_PPAGE, curses.KEY_NPAGE):
                page = max(1, self.screen.getmaxyx()[0]-7)
                self.offset = max(0, self.offset + (page if k == curses.KEY_PPAGE else -page))
            elif k in (curses.KEY_UP, curses.KEY_DOWN):
                if pos == len(self.history):
                    draft = text
                pos = min(len(self.history), max(0, pos + (-1 if k == curses.KEY_UP else 1)))
                text = draft if pos == len(self.history) else self.history[pos]
                cursor = len(text)
            elif k in (curses.KEY_HOME, "\x01"):
                cursor = 0
            elif k in (curses.KEY_END, "\x05"):
                cursor = len(text)
            elif k == curses.KEY_LEFT:
                cursor = max(0, cursor-1)
            elif k == curses.KEY_RIGHT:
                cursor = min(len(text), cursor+1)
            elif k in (curses.KEY_BACKSPACE, "\x7f", "\b") and cursor:
                text = text[:cursor-1] + text[cursor:]
                cursor -= 1
            elif k in (curses.KEY_DC, "\x04"):
                text = text[:cursor] + text[cursor+1:]
            elif k == "\x15":
                text, cursor = "", 0
            elif isinstance(k, str) and k.isprintable():
                text = text[:cursor] + k + text[cursor:]
                cursor += 1
                self.offset = 0
