"""
ndm: replay recorded Rivian CAN through the real CarState + CarController to exercise the EPAS ToiActive re-arm.

Run (from the parent repo root, needs the openpilot LogReader):
  PYTHONPATH=.:opendbc_repo .venv/bin/python opendbc_repo/opendbc/car/rivian/tests/replay_steer_loss.py [segment ...]

Source logs (route 00000036--3b4eae0c10, owner's R1, downloaded 2026-12-06):
  tmp/steer-loss/<N>/rlog.zst for N in 0..25  (real events: segments 12 and 25; the other 24 are the false-trigger sweep)
CAN comes from the log's `can`; CarControl/CarControlSP from the log's carControl/carControlSP.

Open loop: the logged EPAS does not react to our pulses (ToiActive/HandsOnLevel are the recorded values).
Closed loop: a simple EPAS model replaces ToiActive once our actToi differs from the log. It follows the log until then;
afterwards ToiActive is 0 while our actToi is 0, latches 0 when HandsOnLevel (logged) is 2, and returns to 1 three frames
(30 ms) after our actToi 0->1 edge if HandsOnLevel < 2.
"""
import sys
from collections import defaultdict

from opendbc.car.can_definitions import CanData
from opendbc.car.interfaces import gen_empty_fingerprint
from opendbc.car.rivian.interface import CarInterface
from opendbc.car.rivian.riviancan import rivian_checksum
from opendbc.car.rivian.values import CAR

EPAS_ADDR = 0x380
ACM_ADDR = 0x120
RECOVER_FRAMES = 3
LOG_DIR = "tmp/steer-loss"
REAL_EVENT_SEGMENTS = ("12", "25")


def make_ci():
  # The device overrides the 90 deg MADS gate at runtime from param RivianMaxSteeringAngle
  # (openpilot/sunnypilot/selfdrive/car/rivian_lat_angle.py); the logs' initData.params has it at 450.
  import opendbc.sunnypilot.car.rivian.mads as rivian_mads
  rivian_mads.MAX_STEERING_ANGLE = 450.0
  CP = CarInterface.get_params(CAR.RIVIAN_R1, gen_empty_fingerprint(), [], True, False, False)
  CP_SP = CarInterface.get_params_sp(CP, CAR.RIVIAN_R1, gen_empty_fingerprint(), [], True, False, False)
  return CarInterface(CP, CP_SP)


def act_of(dat: bytes) -> int:
  return (dat[3] >> 4) & 1  # ACM_lkaActToi, 0x120 byte 3 bit 4 (the bit panda reads as steer_req)


def toi_of(dat: bytes) -> int:
  return (dat[4] >> 4) & 1  # H_CAN_EPSS_ToiActive, 0x380 byte 4 bit 4


def hands_of(dat: bytes) -> int:
  return (dat[4] >> 6) & 3  # EPAS_HandsOnLevel


def set_toi(dat: bytes, toi: int) -> bytes:
  d = bytearray(dat)
  d[4] = (d[4] & ~0x10) | (toi << 4)
  d[0] = rivian_checksum(EPAS_ADDR, None, d)
  return bytes(d)


class EpasModel:
  def __init__(self):
    self.diverged = False
    self.toi = 1
    self.prev_act = 0
    self.edge_frames = None

  def step(self, log_toi, hands, our_act, log_act):
    if not self.diverged:
      if our_act == log_act:
        self.prev_act = our_act
        return log_toi
      self.diverged = True
      self.toi = log_toi
      self.prev_act = log_act
    if our_act == 0:
      self.toi = 0
      self.edge_frames = None
    else:
      if self.prev_act == 0:
        self.edge_frames = 0
      if self.edge_frames is not None:
        self.edge_frames += 1
        if self.edge_frames >= RECOVER_FRAMES:
          self.edge_frames = None
          if hands < 2:
            self.toi = 1
      if self.toi == 1 and hands == 2:
        self.toi = 0  # trip, latches until the next edge
    self.prev_act = our_act
    return self.toi


def replay(segment, closed_loop):
  from openpilot.tools.lib.logreader import LogReader
  from openpilot.selfdrive.car.helpers import convert_carControlSP

  ci = make_ci()
  model = EpasModel()
  cc = cc_sp = None
  log_act = 0
  t0 = None
  prev_sent_act = None
  rows = []
  for m in LogReader(f"{LOG_DIR}/{segment}/rlog.zst"):
    w = m.which()
    if w == "carControl":
      cc = m.carControl
    elif w == "carControlSP":
      cc_sp = convert_carControlSP(m.carControlSP)
    elif w == "sendcan":
      for c in m.sendcan:
        if c.address == ACM_ADDR:
          log_act = act_of(bytes(c.dat))
    elif w == "can":
      if t0 is None:
        t0 = m.logMonoTime
      frames = []
      log_toi = log_hands = None
      for c in m.can:
        dat = bytes(c.dat)
        if c.address == EPAS_ADDR and c.src == 0:
          log_toi, log_hands = toi_of(dat), hands_of(dat)
          if closed_loop and prev_sent_act is not None:
            dat = set_toi(dat, model.step(log_toi, log_hands, prev_sent_act, log_act))
        frames.append(CanData(c.address, dat, c.src))
      CS, _ = ci.update([(m.logMonoTime, frames)])
      st = ci.CS
      row = dict(t=(m.logMonoTime - t0) / 1e9, log_toi=log_toi, hands=st.hands_on_level, toi=int(st.toi_active),
                 log_act=log_act, fault=st.toi_fault_hold > 0, zero=st.toi_zero_frames, req=st.lat_requested, act=None)
      if cc is not None and cc_sp is not None:
        _, sends = ci.apply(cc, cc_sp, m.logMonoTime)
        for s in sends:
          if s[0] == ACM_ADDR:
            row["act"] = act_of(bytes(s[1]))
            prev_sent_act = row["act"]
        row["req"] = st.lat_requested
      rows.append(row)
  return rows


def find_pulses_faults(rows):
  pulses, faults = [], []
  for p, r in zip(rows, rows[1:], strict=False):
    if p["act"] == 1 and r["act"] == 0 and r["req"]:
      pulses.append(r)
    if r["fault"] and not p["fault"]:
      faults.append(r)
  return pulses, faults


def event_report(rows, label):
  """Per drop (parsed ToiActive 1->0 while we send actToi=1): times relative to the drop."""
  lines = []
  n = len(rows)
  i = 1
  while i < n:
    p, r = rows[i - 1], rows[i]
    if p["toi"] == 1 and r["toi"] == 0 and r["req"] and p["act"] == 1 and r["act"] == 1:
      t_drop = r["t"]
      pulse_ts, fault_t, back_t, hands_ok_t = [], None, None, None
      j = i
      while j < n and rows[j]["t"] - t_drop < 12.0:
        rj = rows[j]
        if rows[j - 1]["act"] == 1 and rj["act"] == 0 and rj["req"]:
          pulse_ts.append(rj["t"] - t_drop)
        if fault_t is None and rj["fault"]:
          fault_t = rj["t"] - t_drop
        if hands_ok_t is None and rj["hands"] < 2:
          hands_ok_t = rj["t"] - t_drop
        if j > i + 3 and rj["toi"] == 1 and rj["act"] == 1:
          back_t = rj["t"] - t_drop
          break
        j += 1
      f = lambda x: None if x is None else round(x, 2)  # noqa: E731
      head = f"  [{label}] drop t={t_drop:.2f}s hands={r['hands']}: HandsOnLevel<2 at +{f(hands_ok_t)}s, "
      tail = f"pulses at +{[f(x) for x in pulse_ts]}s, fault first asserts +{f(fault_t)}s, ToiActive back +{f(back_t)}s"
      lines.append(head + tail)
      i = max(j, i + 1)
    else:
      i += 1
  return lines


def main():
  segs = sys.argv[1:] or [str(i) for i in range(26)]
  totals = defaultdict(int)
  for seg in segs:
    for closed in (False, True):
      label = "closed-loop" if closed else "open-loop"
      rows = replay(seg, closed)
      pulses, faults = find_pulses_faults(rows)
      print(f"[seg {seg} {label}] frames={len(rows)} ({rows[-1]['t']:.1f}s) pulses={len(pulses)} faults={len(faults)}")
      for ln in event_report(rows, label):
        print(ln)
      if seg not in REAL_EVENT_SEGMENTS:
        totals[(label, "pulses")] += len(pulses)
        totals[(label, "faults")] += len(faults)
        for r in pulses:
          print(f"  PULSE outside real events: t={r['t']:.2f} toi={r['toi']} log_toi={r['log_toi']} hands={r['hands']} zero_frames={r['zero']}")
        for r in faults:
          print(f"  FAULT outside real events: t={r['t']:.2f} toi={r['toi']} log_toi={r['log_toi']} hands={r['hands']} zero_frames={r['zero']}")
  print("TOTALS outside real-event segments:", dict(totals))


if __name__ == "__main__":
  main()
