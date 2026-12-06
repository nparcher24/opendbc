"""
ndm: unit tests for the EPAS ToiActive re-arm (carcontroller.py) and the loud-failure fault (carstate.py).
Drives the real CarState + CarController with synthetic EPAS_SystemStatus (0x380) frames built from the Rivian DBC.
Diagnosis and recorded-CAN replay: replay_steer_loss.py (same directory), logs tmp/steer-loss/{12,25}/rlog.zst.
"""
import unittest

from opendbc.car import structs
from opendbc.car.can_definitions import CanData
from opendbc.car.interfaces import gen_empty_fingerprint
from opendbc.car.rivian.carcontroller import REARM_COOLDOWN_FRAMES, REARM_DEBOUNCE_FRAMES, REARM_FRAMES
from opendbc.car.rivian.carstate import FAULT_FRAMES
from opendbc.car.rivian.interface import CarInterface
from opendbc.car.rivian.values import CAR

ACM_ADDR = 0x120


class Harness:
  def __init__(self):
    CP = CarInterface.get_params(CAR.RIVIAN_R1, gen_empty_fingerprint(), [], False, False, False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.RIVIAN_R1, gen_empty_fingerprint(), [], False, False, False)
    self.ci = CarInterface(CP, CP_SP)
    self.n = 0
    self.CC = structs.CarControl()
    self.CC.actuators.torque = 1.0  # saturated request: the output is the rate-limited ramp
    self.CC_SP = structs.CarControlSP()
    self.CC_SP.mads.available = True
    self.sent = []  # (act, torque) per frame
    self.fault = []

  def step(self, toi, hands, lat=True):
    self.CC.latActive = lat
    self.CC.enabled = False
    msg = self.ci.CC.packer.make_can_msg("EPAS_SystemStatus", 0, {"H_CAN_EPSS_ToiActive": toi, "EPAS_HandsOnLevel": hands, "EPAS_TorsionBarTorque": 0.0,
                                                                  "EPAS_SystemStatus_Counter": self.n % 15})
    self.ci.update([(self.n * 10_000_000, [CanData(msg[0], msg[1], msg[2])])])
    self.fault.append(self.ci.CS.out.steerFaultTemporary)
    _, sends = self.ci.apply(self.CC.as_reader(), self.CC_SP, self.n * 10_000_000)
    for s in sends:
      if s[0] == ACM_ADDR:
        d = s[1]
        self.sent.append(((d[3] >> 4) & 1, ((d[2] << 3) | (d[3] >> 5)) - 1024))
    self.n += 1

  def run(self, frames, toi, hands, lat=True):
    for _ in range(frames):
      self.step(toi, hands, lat)

  def pulse_starts(self):
    return [i for i in range(1, len(self.sent)) if self.sent[i - 1][0] == 1 and self.sent[i][0] == 0]


class TestRearm(unittest.TestCase):
  def test_no_pulse_for_normal_engage_lag(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(4, toi=0, hands=0)  # ~40 ms engage lag
    h.run(300, toi=1, hands=0)
    self.assertEqual(h.pulse_starts(), [])
    self.assertFalse(any(h.fault))
    self.assertTrue(all(a == 1 for a, _ in h.sent[5:]))

  def test_no_change_when_toi_active(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(200, toi=1, hands=2)  # a hard override alone changes nothing while ToiActive is 1
    self.assertEqual(h.pulse_starts(), [])
    self.assertFalse(any(h.fault))
    torques = [t for _, t in h.sent[5:]]
    self.assertEqual(torques[:5], [3, 6, 9, 12, 15])  # normal rate-limited ramp

  def test_waits_while_hands_on_level_2_then_pulses(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(60, toi=1, hands=1)
    h.run(100, toi=0, hands=2)  # the drop: EPAS latched off while the driver pushes hard
    self.assertEqual(h.pulse_starts(), [])
    h.run(20, toi=0, hands=1)
    self.assertEqual(len(h.pulse_starts()), 1)  # debounce already elapsed, fires as soon as HandsOnLevel < 2

  def test_pulse_is_3_frames_then_ramp_from_zero(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(60, toi=1, hands=1)
    h.run(REARM_DEBOUNCE_FRAMES + 15, toi=0, hands=1)
    (start,) = h.pulse_starts()[:1]
    self.assertGreater(abs(h.sent[start - 1][1]), 3)  # was applying torque before the pulse
    self.assertEqual(h.sent[start:start + REARM_FRAMES], [(0, 0)] * REARM_FRAMES)
    after = h.sent[start + REARM_FRAMES:start + REARM_FRAMES + 4]
    self.assertEqual(after, [(1, 3), (1, 6), (1, 9), (1, 12)])  # ramp restarts from 0, MAX_RATE_UP 3 per frame

  def test_debounce_boundary(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(REARM_DEBOUNCE_FRAMES, toi=0, hands=1)
    self.assertEqual(h.pulse_starts(), [])
    h.run(3, toi=0, hands=1)
    self.assertEqual(len(h.pulse_starts()), 1)

  def test_cooldown(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(60, toi=1, hands=1)
    h.run(REARM_COOLDOWN_FRAMES * 3, toi=0, hands=1)  # EPAS never recovers
    starts = h.pulse_starts()
    self.assertGreaterEqual(len(starts), 3)
    self.assertTrue(all(b - a >= REARM_COOLDOWN_FRAMES for a, b in zip(starts, starts[1:], strict=False)))

  def test_no_pulse_when_lateral_not_requested(self):
    h = Harness()
    h.run(300, toi=0, hands=0, lat=False)
    self.assertEqual(h.pulse_starts(), [])
    self.assertFalse(any(h.fault))

  def test_fault_after_1s_and_cleared_when_toi_returns(self):
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(60, toi=1, hands=1)
    n0 = h.n
    h.run(FAULT_FRAMES - 1, toi=0, hands=2)  # measured from the drop, not from a pulse
    self.assertFalse(any(h.fault[n0:]))
    h.run(3, toi=0, hands=2)
    self.assertTrue(h.fault[-1])
    h.step(toi=1, hands=1)
    self.assertFalse(h.fault[-1])

  def test_fault_holds_when_lateral_drops_then_expires(self):
    # steerFaultTemporary makes controlsd drop latActive; the fault must not be a one-frame blip
    h = Harness()
    h.run(5, toi=1, hands=0, lat=False)
    h.run(60, toi=1, hands=1)
    h.run(FAULT_FRAMES + 2, toi=0, hands=2)
    h.run(50, toi=0, hands=2, lat=False)
    self.assertTrue(h.fault[-1])
    h.run(100, toi=0, hands=2, lat=False)
    self.assertFalse(h.fault[-1])


if __name__ == "__main__":
  unittest.main()
