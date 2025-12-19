import os
import time

import Swabian.TimeTagger as TT

import ok
from common.ok_wishbone import Wishbone
from common.counter import Counter

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ----------------- 计数窗口个数与窗口长度设置--------------------------#
CAPTURE_SIZE = 1000
WINDOW_TIME_S = 1E-3       # 1e-3 = 1ms

# ------------------FPGA相关设置---------------------------#
XEM_SERIAL = "123456789"

# 用 Counter 把所有通道（含上升沿与下降沿）合并为 1 个虚拟通道，从而得到 event_rate 为真实事件速率，不包括 dummy/zero/info tags
MEASURE_ALL_CHANNELS = True

# 如果只想测量某些通道，把 MEASURE_ALL_CHANNELS = False，并设置需要测的通道
REAL_EDGE_CHANNELS: Optional[List[int]] = None  # 如 [1, -1]

FPGA_LINK_CHANNELS: Optional[List[int]] = None

# --------------------------- 测量设置--------------------------------#
ENABLE_TEST_SIGNAL = False
RESET_STATS_ON_START = True

# --------------------------- statistics 模块（Wishbone）基址
STAT_BASE = 0b100000000000000001010001 << 8

def reset_statistics(wb: Wishbone, base: int = STAT_BASE) -> None:
  # 参考 FPGA Link 的 statistics endpoint：向 offset=8 写入 value=2 触发复位；紧接着写回0
  wb.write(base + 8, 0x2)
  wb.write(base + 8, 0x0)
  time.sleep(0.01)

def read_u64(wb: Wishbone, addr: int) -> int:
  # 读取 64-bit little-endian 计数器：低32在 addr，高32在addr+4
  lo = wb.read(addr)
  hi = wb.read(addr + 4
  return (hi << 32) | lo

class LinkLossMonitor:
  def __init__(self, wb: Wishbone, base: int = STAT_BASE):
    self.wb = wb
    self.base = base
    self.prev = self.read_snapshot()
    self.prev_time = time.time()
  def read_snapshot(self) -> dict:
    return {
      "packet_loss": self.wb.read(self.base + 44),
      "invalid_packets": self.wb.read(self.base + 48),
      "overflowed": self.wb.read(self.base + 64),
      "missed_tags": read_u64(self.wb, self.base + 72),
      "received_tags": read_u64(self.wb, self.base + 56),
      "tag_rate": self.wb.read(self.base + 52),  # tag_rate 包含了所有标签数据：real tags + dummy/zero/info tags
    }

  def update(self) -> Tuple[bool, str, dict]:
    now = time.time()
    cur = self.read_snapshot()
    dt = max(new - self.prev_time, 1e-6)

    d_packetloss = cur["packet_loss"] - self.prev["packet_loss"]
    d_invalid = cur["invalid_packets"] - self.prev["invalid_packets"]
    d_overflow = cur["overflowed"] - self.prev["overflowed"]
    d_missed = cur["missed_tags"] - self.prev["missed_tags"]
    d_rx_tags = cur["received_tags"] - self.prev["received_tags"]

    loss = bool(cur["packet_loss"]) or (d_invalid > 0) or (d_overflowed > 0) or (d_missed > 0)
    msg = (
            f"Link {'LOSS' if loss else 'OK'} | "
            f"Δinvalid={d_invalid} Δoverflow={d_overflow} Δmissed_tags={d_missed} | "
            f"tag_rate_total={cur['tag_rate']} tags/s | "
            f"Δreceived_tags/s≈{int(d_rx_tags/dt)}"
        )
    self.prev = cur
    self.prev_time = now
    return loss, msg, cur


def get_bitfile_path():
  here = os.path.dirname(os.path.abspath(__file__))
  repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
  bitfile = os.path.join(repo_root, "xem8320_reference.bit")
  if not os.path.isfile(bitfile):
    raise FileNotFoundError(f"找不到 bitfile: {bitfile}")
  return bitfile

def setup_fpga_and_counter():
  xem = ok.FrontPanel()
  rc = xem.OpenBySerial(XEM_SERIAL)
  assert rc == ok.FrontPanel.NoError, f"无法打开 XEM8320, serial={XEM_SERIAL}, rc={rc}"
  print(f"已连接 XEM8320 （serial={XEM_SERIAL}）")

  bitfile = get_bitfile_path()
  rc = xem.ConfigureFPGA(bitfile)
  assert rc == ok.FrontPanel.NoError, f"配置 FPGA 失败，rc={rc}"
  time.sleep(1.0)

  wb = Wishbone(xem)
  if RESET_STATS_ON_START:
    reset_statistics(wb)

  counter = Counter(wb, capture_size=CAPTURE_SIZE)
  monitor = LinkLossMonitor(wb)
  # Counter 模块支持的正通道数
  n = int(counter.number_of_channels)
  default_fpga_link_channels = list(range(1, n + 1))

  # TimeTagger 端启用 FPGA link 的通道
  link_channels = default_fpga_link_channels if FPGA_LINK_CHANNELS is None else FPGA_LINK_CHANNELS
  # 用于真实事件速率的 Counter LUT 
  if MEASURE_ALL_CHANNELS:
    edge_channels = []
    for ch in link_channels:
      edge_channels.extend([int(ch), -int(ch)])
  else:
    if not REAL_EDGE_CHANNELS:
      raise ValueError(
        "MEASURE_ALL_CHANNELS=False 时必须指定 REAL_EDGE_CHANNELS，例如[1, -1]"
      )
    edge_channels = list(REAL_EDGE_CHANNELS)

  #合并为一个虚拟通道0
  counter.set_lut_channels({0: edge_channels})
  # 设置窗口长度
  window_size_ticks = int(WINDOW_TIME_S / (1.0 / 3E12))
  counter.set_window_size(windwo_size_ticks)
  counter.start_measurement()
  return xem, counter, monitor, link_channels

def setup_timetagger(link_channels: List[int]):
  tagger = TT.createTimeTagger()
  tagger.enableFpgaLink(link_channels, "", TT.FpgaLinkInterface.SFPP_10GE)
  if ENABLE_TEST_SIGNAL:
    tagger.setTestSignal(link_channels, True)
  return tagger

def _latest_valid(v: bp.ndarray):
  m = ~np.isnan(v)
  if not np.any(m):
    return np.nan
  return float(v[m][-1])

def _mean_valid_last(v: np.ndarray, k: int):
  tail = v[-k:]
  m = ~np.isnan(tail)
  if not np.any(m):
    return np.nan
  return float(np.mean(tail[m]))

def live_plot(counter: Counter, monitor: LinkLossMonitor):
    plt.ion()
    fig, ax = plt.subplots()

    line_valid, = ax.plot([], [], label="每窗口计数（real events）")
    line_nan, = ax.plot([], [], linestyle="none", marker="x", label="NaN（host 读取慢导致的窗口缺失/未填充）")

    ax.set_xlabel("Window index (旧 → 新)")
    ax.set_ylabel(f"Counts per window ({WINDOW_TIME_S*1e3:.3f} ms)")
    ax.legend()

    status_text = ax.text(
        0.5,
        0.97,
        "",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92),
    )

    try:
        while True:
            data = counter.read_data()
            ch0 = data[0]  # 虚拟通道0：合并后的真实事件计数

            x = np.arange(len(ch0))
            valid_mask = ~np.isnan(ch0)
            nan_mask = np.isnan(ch0)

            line_valid.set_data(x[valid_mask], ch0[valid_mask])
            line_nan.set_data(x[nan_mask], np.zeros(np.sum(nan_mask)))

            # === 真实事件速率（real tags/s）===
            latest_cnt = _latest_valid(ch0)
            mean_cnt_50 = _mean_valid_last(ch0, 50)  # 最近 50 个窗口均值，更平滑

            real_rate_latest = (latest_cnt / WINDOW_TIME_S) if np.isfinite(latest_cnt) else np.nan
            real_rate_smooth = (mean_cnt_50 / WINDOW_TIME_S) if np.isfinite(mean_cnt_50) else np.nan

            # === 链路健康（statistics）===
            loss, link_msg, snap = monitor.update()
            tag_rate_total = snap["tag_rate_total"]

            # 估算 padding/辅助 tags 占比（仅作参考）
            if np.isfinite(real_rate_smooth) and tag_rate_total > 0:
                eff = min(max(real_rate_smooth / tag_rate_total, 0.0), 1.0)
                overhead = max(tag_rate_total - real_rate_smooth, 0.0)
            else:
                eff = np.nan
                overhead = np.nan

            # host 读取慢提示
            recent_nan = int(np.sum(np.isnan(ch0[-20:])))  # 最近20窗口 NaN 个数

            status_text.set_text(
                "=== 真实数据速率（real events/s）===\n"
                f"real_rate_latest = {real_rate_latest:,.0f} events/s\n"
                f"real_rate_smooth(50win) = {real_rate_smooth:,.0f} events/s\n"
                "=== FPGA 接收速率（包含 dummy/zero/info tags）===\n"
                f"tag_rate_total = {tag_rate_total:,.0f} tags/s\n"
                f"estimated_overhead ≈ {overhead:,.0f} tags/s | efficiency ≈ {eff*100:5.1f}%\n"
                f"{link_msg}\n"
                f"Counter 最近20个窗口 NaN 数: {recent_nan}（这是 host->PC 读取问题，不是 TTX->FPGA 链路丢数）"
            )

            # 绿色=链路OK；红色=检测到异常
            status_text.get_bbox_patch().set_facecolor("#d6f5d6" if not loss else "#ffd6d6")

            ax.relim()
            ax.autoscale_view()

            fig.canvas.draw()
            fig.canvas.flush_events()
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[INFO] 捕获到 Ctrl+C，退出绘图。")
    finally:
        plt.ioff()
        plt.show()


def main():
    # 1) 配置 FPGA + Counter（得到 Counter 支持的通道数，从而自动决定 link_channels）
    xem, counter, monitor, link_channels = setup_fpga_and_counter()

    # 2) 配置 TimeTagger：启用 FPGA link（建议与 Counter 用相同的通道集合）
    tagger = setup_timetagger(link_channels)

    # 3) 实时绘图：同时显示真实事件速率 & FPGA 接收总 tag_rate
    live_plot(counter, monitor)

    del tagger
    del xem


if __name__ == "__main__":
    main()

  
