import numpy as np
from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.rivian.riviancan import create_lka_steering, create_longitudinal, create_wheel_touch, create_adas_status
from opendbc.car.rivian.values import CarControllerParams, RivianFlags

from opendbc.sunnypilot.car.rivian.mads import MadsCarController

# ndm: EPAS drops ToiActive after a hard driver override (HandsOnLevel 2) and only returns on an actToi 0->1 edge.
# Re-arm: after ToiActive has been 0 for REARM_DEBOUNCE (> the ~40 ms normal engage lag) with HandsOnLevel < 2, send
# actToi=0 / torque 0 for REARM_FRAMES (a single 0 frame may not re-enable, commaai/opendbc#2052), then resume.
REARM_DEBOUNCE_FRAMES = int(0.2 / DT_CTRL)
REARM_FRAMES = 3
REARM_COOLDOWN_FRAMES = int(1.0 / DT_CTRL)


class CarController(CarControllerBase, MadsCarController):
  def __init__(self, dbc_names, CP, CP_SP):
    CarControllerBase.__init__(self, dbc_names, CP, CP_SP)
    MadsCarController.__init__(self)
    self.apply_torque_last = 0
    self.packer = CANPacker(dbc_names[Bus.pt])

    self.cancel_frames = 0
    self.rearm_left = 0
    self.last_rearm_frame = -REARM_COOLDOWN_FRAMES

  def update(self, CC, CC_SP, CS, now_nanos):
    MadsCarController.update(self, CC, CC_SP, CS)
    actuators = CC.actuators
    can_sends = []

    apply_torque = 0
    steer_max = round(float(np.interp(CS.out.vEgoRaw, CarControllerParams.STEER_MAX_LOOKUP[0],
                                      CarControllerParams.STEER_MAX_LOOKUP[1])))
    if self.mads.lat_active:
      new_torque = int(round(CC.actuators.torque * steer_max))
      apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last,
                                                      CS.out.steeringTorque, CarControllerParams, steer_max)

    # ndm: re-arm the EPAS torque overlay (see constants above). lat_requested feeds CarState's ToiActive-loss timer.
    CS.lat_requested = self.mads.lat_active
    act_toi = self.mads.lat_active
    if not self.mads.lat_active:
      self.rearm_left = 0
    elif self.rearm_left == 0 and CS.toi_zero_frames > REARM_DEBOUNCE_FRAMES and CS.hands_on_level < 2 and \
         self.frame - self.last_rearm_frame >= REARM_COOLDOWN_FRAMES:
      self.rearm_left = REARM_FRAMES
      self.last_rearm_frame = self.frame
    if self.rearm_left > 0:
      self.rearm_left -= 1
      act_toi = False
      apply_torque = 0  # apply_torque_last becomes 0 below so the ramp restarts from 0, matching panda's desired_torque_last

    # send steering command
    self.apply_torque_last = apply_torque
    can_sends.append(create_lka_steering(self.packer, self.frame, CS.acm_lka_hba_cmd, apply_torque, CC.enabled, CC.latActive, self.mads,
                                         act_toi))

    if self.frame % 5 == 0 and not (self.CP.flags & RivianFlags.GEN2):
      can_sends.append(create_wheel_touch(self.packer, CS.sccm_wheel_touch, self.mads.lat_active))

    # Longitudinal control
    if self.CP.openpilotLongitudinalControl:
      accel = float(np.clip(actuators.accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
      can_sends.append(create_longitudinal(self.packer, self.frame, accel, CC.enabled))
    else:
      interface_status = None
      if CC.cruiseControl.cancel:
        # if there is a noEntry, we need to send a status of "available" before the ACM will accept "unavailable"
        # send "available" right away as the VDM itself takes a few frames to acknowledge
        interface_status = 1 if self.cancel_frames < 5 else 0
        self.cancel_frames += 1
      else:
        self.cancel_frames = 0

      for msg in CS.vdm_adas_status:
        can_sends.append(create_adas_status(self.packer, msg, interface_status))

    new_actuators = actuators.as_builder()
    new_actuators.torque = apply_torque / steer_max
    new_actuators.torqueOutputCan = apply_torque

    self.frame += 1
    return new_actuators, can_sends
