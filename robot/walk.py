#!/usr/bin/env python3
"""Start or stop the robot's on-board walking, over USB or over Bluetooth.

One script, one behaviour, two transports -- pick with --device:

    --device COM4          USB serial (also /dev/ttyUSB0, /dev/cu.usbserial-...)
    --device BT            Bluetooth, found by scanning for --name
    --device BT:AA:BB:...  Bluetooth, by address, skipping the scan

BT is matched case-insensitively, and BLE is accepted as a synonym.

Two behaviours, chosen by whether --seconds is given:

    no --seconds   toggle. Send `y` once and return. The firmware's `y` is
                   itself a toggle, so one run starts the robot and the next
                   run stops it.
    --seconds S    walk for S seconds: send `y`, wait, send `y` again.

Everything after the transport is choosing itself is identical, which is why
this is one file rather than two.

This drives the policy already flashed into the board -- nothing is computed
here. For the PC-in-the-loop version, where the network runs on this machine,
see run_policy.py.

The robot must be on the floor with its battery switched on. On USB power
alone the servos do not hold, and it will look like a policy that froze.

One asymmetry between the transports is worth knowing, and it is the
firmware's, not this script's: the on-board policy prints through
`Serial.println`, not `printToAllPorts`, so `yt`'s self-test result and `yq`'s
telemetry do NOT come back over BLE. Over Bluetooth the tokens arrive and the
robot acts on them, but what you read back is the ordinary command echo. Use
the cable for those two.

Usage:
    python robot/walk.py --device COM4                 # start
    python robot/walk.py --device COM4                 # ...and stop
    python robot/walk.py --device COM4 --seconds 7
    python robot/walk.py --device BT --scan            # list what is nearby
    python robot/walk.py --device BT --seconds 7
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

# Nordic UART, which is what OpenCat's bleUart.h implements.
UART_RX = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"   # we write here
UART_TX = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"   # the robot notifies here


# --------------------------------------------------------------------------
# transports: same three methods, so run() cannot tell them apart
# --------------------------------------------------------------------------

class SerialLink:
    def __init__(self, port: str, baud: int):
        import serial                   # pyserial, in requirements.txt
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, baud, 0.05
        # Asserting DTR/RTS resets the ESP32: it would reboot the board instead
        # of talking to it. Every PowerShell tool in this repo clears them too.
        s.dtr = False
        s.rts = False
        s.open()
        s.reset_input_buffer()
        self.ser = s

    async def send(self, token: str) -> None:
        self.ser.write(token.encode() + b"\n")   # lower-case tokens end with \n

    async def read_back(self, seconds: float) -> str:
        out, end = bytearray(), time.monotonic() + seconds
        while time.monotonic() < end:
            n = self.ser.in_waiting
            if n:
                out += self.ser.read(n)
            else:
                await asyncio.sleep(0.01)
        return out.decode("utf-8", "replace").strip()

    async def close(self) -> None:
        self.ser.close()


class BleLink:
    def __init__(self, client):
        self.client = client
        self.buf = bytearray()

    async def open(self) -> None:
        await self.client.start_notify(UART_TX, lambda _, d: self.buf.extend(d))
        await asyncio.sleep(2.0)        # let the connect banner flush
        self.buf.clear()

    async def send(self, token: str) -> None:
        await self.client.write_gatt_char(UART_RX, token.encode() + b"\n",
                                          response=False)

    async def read_back(self, seconds: float) -> str:
        await asyncio.sleep(seconds)
        text = bytes(self.buf).decode("utf-8", "replace").strip()
        self.buf.clear()
        return text

    async def close(self) -> None:
        await self.client.stop_notify(UART_TX)


# --------------------------------------------------------------------------
# the part that is the same for both
# --------------------------------------------------------------------------

async def run(link, token: str, seconds: float, listen: float) -> None:
    print(f"-> {token}")
    await link.send(token)
    reply = await link.read_back(listen)
    if reply:
        print(reply)

    if seconds <= 0:
        print("toggle only: run this again to send the other half")
        return

    print(f"walking for {seconds:g} s (Ctrl-C stops early)")
    try:
        await asyncio.sleep(seconds)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\ninterrupted")
    print(f"-> {token}  (stop)")
    await link.send(token)
    reply = await link.read_back(listen)
    if reply:
        print(reply)


# --------------------------------------------------------------------------
# finding the robot over BLE
# --------------------------------------------------------------------------

async def ble_scan(timeout: float, verbose: bool):
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    rows = []
    for addr, (dev, adv) in found.items():
        name = dev.name or adv.local_name or ""
        rows.append((addr, name, adv.rssi))
        if verbose:
            print(f"{addr}  rssi {adv.rssi:4d}  {name!r}")
    return rows


async def ble_pick(name_filter: str, timeout: float) -> str:
    hits = [r for r in await ble_scan(timeout, verbose=False)
            if name_filter.lower() in r[1].lower()]
    if not hits:
        sys.exit(f"no BLE device whose name contains {name_filter!r}. Run with "
                 f"--scan to list what is nearby, then use --device BT:<address>. "
                 f"The robot advertises as <name>_BLE, and BLE allows one "
                 f"connection at a time -- disconnect the phone app first.")
    if len(hits) > 1:
        listed = "\n  ".join(f"{a}  rssi {r:4d}  {n!r}" for a, n, r in hits)
        sys.exit(f"{len(hits)} devices match {name_filter!r} -- pick one with "
                 f"--device BT:<address>:\n  {listed}")
    addr, name, rssi = hits[0]
    print(f"found {name!r} at {addr} (rssi {rssi})")
    return addr


# --------------------------------------------------------------------------

def is_bluetooth(device: str) -> bool:
    d = device.lower()
    return d in ("bt", "ble") or d.startswith(("bt:", "ble:"))


async def main_async(args) -> None:
    if is_bluetooth(args.device):
        from bleak import BleakClient
        _, _, rest = args.device.partition(":")
        address = rest or await ble_pick(args.name, args.timeout)
        async with BleakClient(address, timeout=20.0) as client:
            print(f"connected: {client.is_connected}")
            link = BleLink(client)
            await link.open()
            try:
                await run(link, args.token, args.seconds, args.listen)
            finally:
                await link.close()
    else:
        link = SerialLink(args.device, args.baud)
        try:
            await run(link, args.token, args.seconds, args.listen)
        finally:
            await link.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", required=True, metavar="DEV",
                    help="'COM4' or '/dev/ttyUSB0' for USB; 'BT' to scan for the "
                         "robot over Bluetooth; 'BT:AA:BB:CC:DD:EE:FF' to skip "
                         "the scan")
    ap.add_argument("--token", default="y",
                    help="token to send (default 'y'; 'yt' self-test, 'yq' "
                         "telemetry -- the last two only report over USB)")
    ap.add_argument("--seconds", type=float, default=0.0, metavar="S",
                    help="walk for S seconds, then send the token again to stop. "
                         "Omit for a plain toggle")
    ap.add_argument("--listen", type=float, default=1.0, metavar="S",
                    help="how long to collect the firmware's replies (default 1.0)")
    ap.add_argument("--baud", type=int, default=921600,
                    help="USB only: the firmware's UART0 rate (default 921600)")
    ap.add_argument("--name", default="Bittle", metavar="SUBSTRING",
                    help="Bluetooth only: name substring to scan for "
                         "(default 'Bittle')")
    ap.add_argument("--timeout", type=float, default=10.0,
                    help="Bluetooth only: scan timeout in seconds (default 10)")
    ap.add_argument("--scan", action="store_true",
                    help="Bluetooth only: list every BLE device nearby and exit")
    args = ap.parse_args()

    if args.scan:
        if not is_bluetooth(args.device):
            sys.exit("--scan only applies to --device BT")
        asyncio.run(ble_scan(args.timeout, verbose=True))
        return 0

    if not args.token.startswith("y"):
        sys.exit(f"refusing to send {args.token!r}: this tool only sends y-tokens")

    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
