"""The ESP32 with an INMP441 microphone, connected with a USB cable.

The board runs esp32_microphone/esp32_microphone.ino and sends packets:
'VOX1', packet number (1 byte), checksum (2 bytes), 256 sound values (16 bit).
"""
import queue
import threading
import time

import numpy as np

BAUD = 921600
MARK = b"VOX1"
BLOCK = 256
SIZE = len(MARK) + 3 + 2 * BLOCK
USB_MAKERS = {0x10C4, 0x1A86, 0x0403, 0x303A}      # CP210x, CH340, FTDI, Espressif

NO_BOARD = ("The ESP32 was not found. Use a USB cable that can carry data (many phone cables only charge), "
            "try another USB socket, and install the USB driver of the board.")
PORT_IN_USE = ("The ESP32 is used by another program. Close the Serial Monitor of the Arduino program, "
               "then try again.")
NO_PACKETS = ("The ESP32 is connected but sends no sound. Upload the file esp32_microphone.ino to it "
              "with the Arduino program.")
LOST = "The connection to the ESP32 was lost. Check the USB cable, then start again."


class PacketReader:
    """Finds the packets in the bytes from the cable; replaces lost ones with silence."""

    def __init__(self):
        self.buffer = b""
        self.last = None
        self.good = self.lost = 0

    def feed(self, data):
        self.buffer += data
        found = []
        while True:
            start = self.buffer.find(MARK)
            if start < 0:
                self.buffer = self.buffer[-(len(MARK) - 1):]
                break
            self.buffer = self.buffer[start:]
            if len(self.buffer) < SIZE:
                break
            number = self.buffer[4]
            checksum = int.from_bytes(self.buffer[5:7], "little")
            sound = np.frombuffer(self.buffer[7:SIZE], dtype="<i2")
            if int(sound.astype(np.int64).sum()) & 0xFFFF != checksum:
                self.buffer = self.buffer[1:]          # not a real packet: search on
                continue
            self.buffer = self.buffer[SIZE:]
            missing = 0 if self.last is None else (number - self.last - 1) % 256
            if missing < 60:
                self.lost += missing
                found += [np.zeros(BLOCK, np.float32)] * missing
            self.last = number
            self.good += 1
            found.append(sound.astype(np.float32) / 32768)
        return np.concatenate(found) if found else np.zeros(0, np.float32)


def find_port():
    """Name of the USB port with the board, or None."""
    from serial.tools import list_ports
    ports = [p for p in list_ports.comports() if p.vid in USB_MAKERS]
    return ports[0].device if ports else None


def _open(port):
    import serial
    link = serial.Serial()
    link.port, link.baudrate, link.timeout, link.write_timeout = port, BAUD, 0.05, 0.5
    link.dtr = link.rts = False          # otherwise some boards are held in reset
    try:
        link.open()
    except (serial.SerialException, OSError) as exc:
        raise RuntimeError(PORT_IN_USE) from exc
    return link


class Esp32Microphone:
    """Same use as audio.Microphone: start(), take(), stop()."""

    def __init__(self):
        self.blocks = queue.SimpleQueue()
        self.link = None
        self.problem = None

    def start(self, wait=4.0):
        port = find_port()
        if port is None:
            raise RuntimeError(NO_BOARD)
        self.link = _open(port)
        self.reader, self.problem, self.running = PacketReader(), None, True
        self.last_sound = time.monotonic() + wait
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        end = time.monotonic() + wait            # the board restarts when the port opens
        while not self.reader.good and time.monotonic() < end and not self.problem:
            time.sleep(0.05)
        if not self.reader.good:
            self.stop()
            raise RuntimeError(self.problem or NO_PACKETS)

    def _read(self):
        try:
            while self.running:
                sound = self.reader.feed(self.link.read(max(1, self.link.in_waiting)))
                if len(sound):
                    self.blocks.put(sound)
                    self.last_sound = time.monotonic()
        except Exception:
            if self.running:
                self.problem = LOST

    def take(self):
        if not self.problem and time.monotonic() - self.last_sound > 3:
            self.problem = LOST
        if self.problem:
            raise RuntimeError(self.problem)
        blocks = []
        while not self.blocks.empty():
            blocks.append(self.blocks.get())
        return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)

    def light(self, on):
        """The small light on the board: on = a registered person is speaking."""
        try:
            self.link.write(b"K" if on else b"U")
        except Exception:
            pass                                  # only a light; the sound matters

    def stop(self):
        self.running = False
        if self.link is not None:
            if self.thread is not threading.current_thread():
                self.thread.join(1)
            self.light(False)
            self.link.close()
            self.link = None


def judge_sound(sound):
    """(good?, advice) for a few seconds in which somebody was speaking."""
    if len(sound) < 8000:
        return False, "Too little sound arrived. Use a shorter USB cable or another USB socket."
    if np.ptp(sound) < 1e-4:
        return False, ("The microphone sends nothing. Check the wires SD (33), WS (25), SCK (26), VDD (3V3) "
                       "and GND. The pins must be soldered to the microphone.")
    if np.mean(np.abs(sound) > 0.99) > 0.05:
        return False, "The sound is broken noise. A wire is loose: push in SD, WS and SCK again, and L/R to GND."
    parts = sound[:len(sound) // 1600 * 1600].reshape(-1, 1600)
    loud = np.sqrt(np.mean((parts - parts.mean(axis=1, keepdims=True)) ** 2, axis=1))
    if np.percentile(loud, 90) < 0.004:
        return False, ("The sound is very quiet. Speak at 20 to 30 cm from the microphone. If it stays quiet, "
                       "check the L/R wire: it must go to GND.")
    return True, "The microphone hears you clearly."


def check(progress, hear=lambda sound: None, seconds=5):
    """Test cable, program and microphone one after another.

    -> [(name, good?, explanation)]; stops at the first problem."""
    progress("Looking for the ESP32...")
    port = find_port()
    if port is None:
        return [("USB cable", False, NO_BOARD)]
    steps, microphone = [("USB cable", True, f"ESP32 found on {port}.")], Esp32Microphone()
    try:
        microphone.start()
    except RuntimeError as exc:
        return steps + [("Program on the ESP32", False, str(exc))]
    try:
        progress(f"Speak now for {seconds} seconds...")
        microphone.take()
        heard, end = [], time.monotonic() + seconds
        while time.monotonic() < end:
            time.sleep(0.1)
            heard.append(microphone.take())
            hear(heard[-1])
        reader = microphone.reader
        steps.append(("Program on the ESP32", True, f"Sound arrives. Lost on the way: "
                      f"{reader.lost / max(1, reader.lost + reader.good):.1%}."))
        steps.append(("Microphone", *judge_sound(np.concatenate(heard))))
    except RuntimeError as exc:
        steps.append(("Program on the ESP32", False, str(exc)))
    finally:
        microphone.stop()
    return steps
