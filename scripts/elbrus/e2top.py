#!/usr/bin/env python3
"""e2top - htop-like system monitor that runs on Elbrus (e2k), x86 and ARM.

ASCII-only output so it works under the POSIX/C locale (no UTF-8 needed).
Stdlib only: curses, no psutil.

Usage:
    e2top              interactive (q quit, up/down move, m sort mem, c sort cpu)
    e2top -b [n]       batch mode, print n snapshots (default 1), no curses
    e2top -d 2         refresh every 2 s
"""
import argparse
import glob
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass


def read_file(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("ascii", "replace")
    except OSError:
        return ""


def read_int(path, default=0):
    try:
        return int(read_file(path).strip())
    except ValueError:
        return default


# ---------------------------------------------------------------- CPU

def cpu_times():
    """per-core jiffies: {label: (user,nice,system,idle,iowait,irq,sirq,steal)}"""
    out = {}
    for line in read_file("/proc/stat").splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        label = parts[0][3:] or "all"
        v = [int(x) for x in parts[1:9]]
        v += [0] * (8 - len(v))
        out[label] = tuple(v)
    return out


def cpu_freq():
    """best-effort current MHz per core, or None."""
    freqs = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
        v = read_int(p, -1)
        if v > 0:
            freqs.append(v / 1000.0)
    if freqs:
        return freqs
    # Elbrus lcc boards often have no cpufreq sysfs; try cpuinfo
    for line in read_file("/proc/cpuinfo").splitlines():
        low = line.lower()
        if "mhz" in low or low.startswith("clock"):
            try:
                freqs.append(float(line.split(":")[1].split()[0]))
            except (ValueError, IndexError):
                pass
    return freqs or None


def cpu_model():
    info = read_file("/proc/cpuinfo")
    for key in ("model name", "Hardware", "Machine model", "cpu model", "Emarch"):
        for line in info.splitlines():
            if line.lower().startswith(key.lower()):
                return line.split(":", 1)[1].strip()
    return os.uname().machine or "unknown"


# ---------------------------------------------------------------- mem

def meminfo():
    m = {}
    for line in read_file("/proc/meminfo").splitlines():
        k, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            m[k] = int(parts[0])  # kB
    return m


def loadavg():
    return read_file("/proc/loadavg").split()[:3]


# ---------------------------------------------------------------- thermal

def temps():
    """[(name, celsius)] from thermal zones and hwmon sensors."""
    out = []
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone[0-9]*")):
        name = read_file(z + "/type").strip() or os.path.basename(z)
        t = read_int(z + "/temp", -1)
        if t >= 0:
            out.append((name, t / 1000.0))
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon[0-9]*")):
        chip = read_file(h + "/name").strip() or os.path.basename(h)
        for lbl in sorted(glob.glob(h + "/temp*_input")):
            t = read_int(lbl, -1)
            base = lbl[:-6]
            cap = read_file(base + "_label").strip()
            if t >= 0 and abs(t) < 200000:
                out.append((chip + ":" + (cap or os.path.basename(base)), t / 1000.0))
    return out


# ---------------------------------------------------------------- disk / net

def diskstats():
    """{dev: (read_bytes, write_bytes, io_ms)} from /proc/diskstats, whole disks only."""
    out = {}
    for line in read_file("/proc/diskstats").splitlines():
        p = line.split()
        if len(p) < 14:
            continue
        name = p[2]
        if name.startswith(("loop", "ram", "zram", "dm-", "sr")):
            continue
        if is_partition(name):
            continue
        rb, wb = int(p[5]) * 512, int(p[9]) * 512
        io_ms = int(p[12])  # io ticks in ms, wall-clock capped per device
        out[name] = (rb, wb, io_ms)
    return out


def is_partition(name):
    # vda1, sda2 -> yes; mmcblk0p1 -> yes; nvme0n1 -> no; nvme0n1p1 -> yes
    import re
    if re.fullmatch(r"(nvme\d+n\d+|mmcblk\d+)", name):
        return False
    if re.fullmatch(r"(nvme\d+n\d+|mmcblk\d+)p\d+", name):
        return True
    return bool(re.fullmatch(r"[a-z]+\d+", name)) and not re.fullmatch(r"[a-z]+\d*[a-z]", name)


def netdev():
    out = {}
    lines = read_file("/proc/net/dev").splitlines()[2:]
    for line in lines:
        name, _, rest = line.partition(":")
        f = rest.split()
        if len(f) > 9:
            out[name.strip()] = (int(f[1]), int(f[9]))
    return out


# ---------------------------------------------------------------- gpu

PCI_CLASS_GPU = ("0x0300", "0x0302", "0x0380")


def gpu_info():
    """[(vendor, model, extra_dict)] via sysfs pci; tries amdgpu/nvidia stats."""
    gpus = []
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        cls = read_file(d + "/class")[:6]
        if cls not in PCI_CLASS_GPU:
            continue
        vendor = read_file(d + "/vendor").strip()
        device = read_file(d + "/device").strip()
        ven_name = {0x1002: "AMD/ATI", 0x10DE: "NVIDIA", 0x8086: "Intel",
                    0x1D95: "Elbrus/JSI", 0x1234: "QEMU/Bochs",
                    0x1AF4: "Virtio"}.get(int(vendor, 16) if vendor else 0, vendor)
        label = read_file(d + "/label").strip() or ("device " + device)
        extra = {"pci": os.path.basename(d)}
        # amdgpu stats
        for card in glob.glob(d + "/drm/card[0-9]*"):
            bp = card + "/gpu_busy_percent"
            if os.path.exists(bp):
                extra["busy"] = read_int(bp, -1)
            ft = card + "/device/mem_info_vram_used"
            if os.path.exists(ft):
                extra["vram_used"] = read_int(ft, 0)
                extra["vram_total"] = read_int(card + "/device/mem_info_vram_total", 0)
            ft2 = card + "/device/hwmon/hwmon*/temp1_input"
            g = glob.glob(ft2)
            if g:
                extra["temp"] = read_int(g[0], -1) / 1000.0
        gpus.append((ven_name, label, extra))
    # nvidia-smi (fallback if sysfs has no gpu, e.g. proprietary driver)
    if not gpus:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,"
                                "memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, timeout=5)
            if r.returncode == 0:
                for line in r.stdout.decode("ascii", "replace").splitlines():
                    f = [x.strip() for x in line.split(",")]
                    if len(f) >= 5:
                        gpus.append(("NVIDIA", f[0], {"busy": int(f[1]),
                                                      "vram_used": int(f[2]) << 20,
                                                      "vram_total": int(f[3]) << 20,
                                                      "temp": float(f[4])}))
        except (OSError, subprocess.TimeoutExpired):
            pass
    return gpus


# ---------------------------------------------------------------- procs

def proc_list(show_kthreads=False):
    """[(pid, comm, cpu_ticks, rss_kb)]"""
    out = []
    for pid_dir in glob.glob("/proc/[0-9]*"):
        pid_str = pid_dir[6:]
        if not pid_str.isdigit():
            continue
        pid = int(pid_str)
        if not show_kthreads and not read_file(pid_dir + "/cmdline").strip("\0 ").strip():
            continue  # kernel thread
        stat = read_file(pid_dir + "/stat")
        if not stat:
            continue
        try:
            rp = stat[stat.rindex(")") + 2:]  # comm can contain spaces/parens
            fields = rp.split()
            utime, stime = int(fields[11]), int(fields[12])
            rss_pages = int(fields[21])
        except (ValueError, IndexError):
            continue
        comm = read_file(pid_dir + "/comm").strip()
        if not comm:
            comm = stat[stat.find("(") + 1:stat.rindex(")")]
        out.append((pid, comm, utime + stime, rss_pages * 4))
    return out


def proc_cmdline(pid):
    raw = read_file("/proc/%d/cmdline" % pid)
    args = raw.split("\0")
    return " ".join(a for a in args if a)[:200] or "[" + read_file("/proc/%d/comm" % pid).strip() + "]"


# ---------------------------------------------------------------- render

def human(n, suffix="B"):
    for unit in ("", "K", "M", "G", "T"):
        if abs(n) < 1024 or unit == "T":
            return "%.1f%s%s" % (n, unit, suffix) if unit else "%d%s" % (n, suffix)
        n /= 1024.0
    return "%dB" % n


def bar(frac, width):
    if frac != frac:  # NaN
        frac = 0
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return "[" + "#" * full + "-" * (width - full) + "]"


class Sampler:
    def __init__(self):
        self.prev_cpu = cpu_times()
        self.prev_disk = diskstats()
        self.prev_net = netdev()
        self.prev_procs = {p[0]: p[2] for p in proc_list()}
        self.t0 = time.time()
        self.cores = None

    def snapshot(self):
        now = time.time()
        dt = max(now - self.t0, 1e-3)
        self.t0 = now
        cpu = cpu_times()
        usage = {}
        for k, v in cpu.items():
            pv = self.prev_cpu.get(k)
            if pv is None:
                continue
            d = [a - b for a, b in zip(v, pv)]
            tot = sum(d)
            busy = tot - d[3] - d[4]
            usage[k] = (busy / tot if tot else 0.0, d)
        self.prev_cpu = cpu
        disk = diskstats()
        drate = {}
        for k, (rb, wb, busy) in disk.items():
            pr = self.prev_disk.get(k)
            if pr:
                drate[k] = ((rb - pr[0]) / dt, (wb - pr[1]) / dt,
                            (busy - pr[2]) / dt)
            else:
                drate[k] = (0.0, 0.0, 0.0)
        self.prev_disk = disk
        net = netdev()
        nrate = {}
        for k, (rx, tx) in net.items():
            pr = self.prev_net.get(k)
            if pr:
                nrate[k] = ((rx - pr[0]) / dt, (tx - pr[1]) / dt)
        self.prev_net = net
        procs = proc_list()
        now_ticks = {p[0]: p[2] for p in procs}
        hz = os.sysconf("SC_CLK_TCK")
        plist = []
        for pid, comm, ticks, rss in procs:
            d = ticks - self.prev_procs.get(pid, ticks)
            plist.append((pid, comm, 100.0 * d / hz / dt, rss))
        self.prev_procs = now_ticks
        return {"dt": dt, "cpu": usage, "disk": drate, "net": nrate,
                "procs": plist, "mem": meminfo(), "temps": temps(),
                "freqs": cpu_freq()}


def render_text(s, sort_by="cpu", width=80, nproc=12):
    lines = []
    up = read_file("/proc/uptime").split()
    upt = int(float(up[0])) if up else 0
    lines.append("%s | %d cores | up %dd%dh%02dm | load %s" %
                 (cpu_model(), max(len(s["cpu"]) - 1, 1),
                  upt // 86400, upt % 86400 // 3600, upt % 3600 // 60,
                  " ".join(loadavg()) or "?"))
    freqs = s["freqs"]
    cores = [k for k in s["cpu"] if k != "all"]
    cores.sort(key=lambda x: int(x) if x.isdigit() else 0)
    allu = s["cpu"].get("all", (0.0,))[0]
    freq_note = " @ %.0f MHz" % (sum(freqs) / len(freqs)) if freqs else ""
    lines.append("ALL%s %5.1f%% %s" % (freq_note, allu * 100, bar(allu, width - 22)))
    pair_w = (width - 14) // 2
    for i in range(0, min(len(cores), 16), 2):
        row = ""
        for k in cores[i:i + 2]:
            u = s["cpu"][k][0]
            lbl = k if k.isdigit() else str(cores.index(k))
            row += "%3s %5.1f%% %s" % (lbl, u * 100, bar(u, pair_w - 12))
        lines.append(row.rstrip())
    m = s["mem"]
    total = m.get("MemTotal", 0)
    avail = m.get("MemAvailable", m.get("MemFree", 0))
    used = total - avail
    lines.append("MEM %6s/%-6s %s | swap %s/%s | cache %s" %
                 (human(used << 10), human(total << 10),
                  bar(used / total if total else 0, 20),
                  human((m.get("SwapTotal", 0) - m.get("SwapFree", 0)) << 10),
                  human(m.get("SwapTotal", 0) << 10),
                  human(m.get("Cached", 0) << 10)))
    if s["temps"]:
        lines.append("TEMP " + " | ".join("%s %.0fC" % (n[:18], c) for n, c in s["temps"][:4]))
    gpus = gpu_info()
    if gpus:
        for ven, label, e in gpus:
            row = "GPU  %s %s" % (ven, label)
            if "busy" in e and e["busy"] >= 0:
                row += " | %3d%% %s" % (e["busy"], bar(e["busy"] / 100.0, 20))
            if e.get("vram_total"):
                row += " | vram %s/%s" % (human(e["vram_used"]), human(e["vram_total"]))
            if e.get("temp", -1) >= 0:
                row += " | %.0fC" % e["temp"]
            lines.append(row)
    else:
        lines.append("GPU  none detected (no PCI display class / nvidia-smi)")
    dstats = [(k, v) for k, v in s["disk"].items() if v[0] or v[1]]
    for k, (r, w, util) in sorted(dstats, key=lambda x: -(x[1][0] + x[1][1]))[:3]:
        lines.append("DISK %-6s r %6s/s w %6s/s util %4.1f%%" % (k, human(r), human(w), util * 100))
    nstats = [(k, v) for k, v in s["net"].items() if k != "lo" and (v[0] or v[1])]
    for k, (rx, tx) in sorted(nstats, key=lambda x: -(x[1][0] + x[1][1]))[:3]:
        lines.append("NET  %-8s dn %7s/s up %7s/s" % (k, human(rx), human(tx)))
    lines.append("    PID %5s %5s  %s" % ("CPU%", "MEM", "COMMAND"))
    plist = sorted(s["procs"], key=lambda p: -(p[2] if sort_by == "cpu" else p[3]))
    for pid, comm, cpu_pct, rss in plist[:nproc]:
        lines.append("%7d %4.1f %5s  %s" % (pid, cpu_pct, human(rss << 10), comm[:40]))
    return "\n".join(lines)


# ---------------------------------------------------------------- interactive UI
# no curses (absent on the Elbrus python build): raw ANSI + termios instead

def read_key(timeout):
    """single key: char, or 'UP'/'DOWN', or None on timeout."""
    import select
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    if not r:
        return None
    ch = os.read(0, 1)
    if ch == b"\x1b":
        r, _, _ = select.select([sys.stdin], [], [], 0.05)
        if r:
            seq = os.read(0, 2)
            if seq == b"[A":
                return "UP"
            if seq == b"[B":
                return "DOWN"
        return "ESC"
    return ch.decode("ascii", "replace")


def run_interactive(sampler, delay):
    import termios
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print(render_text(sampler.snapshot()))
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    out = sys.stdout
    out.write("\x1b[?25l\x1b[2J")  # hide cursor, clear
    try:
        new = list(old)
        new[3] &= ~(termios.ICANON | termios.ECHO)  # cbreak
        termios.tcsetattr(fd, termios.TCSANOW, new)
        sel, sort_by = 0, "cpu"
        while True:
            s = sampler.snapshot()
            import fcntl
            import struct
            try:
                ts = fcntl.ioctl(1, termios.TIOCGWINSZ, b"\0" * 8)
                h, w = struct.unpack("hh", ts[:4])
            except OSError:
                h, w = 24, 80
            nproc = max(h - 13, 4)
            text = render_text(s, sort_by, min(w, 160), nproc)
            rows = text.split("\n")
            proc_hdr = next((i for i, r in enumerate(rows) if r.startswith("    PID")),
                            len(rows) - 1)
            sel = max(0, min(sel, len(rows) - proc_hdr - 2))
            out.write("\x1b[H\x1b[J")
            for i, row in enumerate(rows):
                if i >= h - 1:
                    break
                if proc_hdr < i == proc_hdr + 1 + sel:
                    row = "\x1b[7m%s\x1b[27m" % row
                out.write(row + "\x1b[K\r\n")
            out.write("\x1b[2m q quit | up/down select | c cpu | m mem sort \x1b[22m\x1b[K")
            out.flush()
            deadline = time.time() + delay
            quit_now = False
            while time.time() < deadline and not quit_now:
                key = read_key(max(deadline - time.time(), 0.0))
                if key is None:
                    break
                if key in ("q", "ESC"):
                    quit_now = True
                    break
                if key == "UP":
                    sel = max(0, sel - 1)
                elif key == "DOWN":
                    sel += 1
                elif key == "m":
                    sort_by = "mem"
                elif key == "c":
                    sort_by = "cpu"
            if quit_now:
                break
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)
        out.write("\x1b[?25h\x1b[0m\r\n")
        out.flush()


def main():
    ap = argparse.ArgumentParser(prog="e2top", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--batch", action="store_true", help="print snapshots and exit")
    ap.add_argument("-n", "--count", type=int, default=1, help="snapshots in batch mode")
    ap.add_argument("-d", "--delay", type=float, default=2.0, help="refresh seconds")
    args = ap.parse_args()

    sampler = Sampler()
    sampler.snapshot()  # seed counters
    if args.batch:
        for i in range(args.count):
            if i:
                time.sleep(args.delay)
            print()
            print(render_text(sampler.snapshot()))
        return
    run_interactive(sampler, args.delay)


if __name__ == "__main__":
    main()
