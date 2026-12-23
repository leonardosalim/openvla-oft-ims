"""
recovery.py

Stall detection and recovery around the policy.

Why it exists: the policy is deterministic. The same camera images always give the same actions.
If the arm stops moving (it pushes against something, or it hovers and cannot decide), the next
images are the same as the last ones, so the policy repeats the same actions until the time limit.
Asking the model again cannot help. Only a change of the robot's state can.

A stall means: for `still` steps the gripper stayed inside a small box, did not rotate, and its fingers
did not move (or the open/close command kept flipping, which is the "cannot decide" case).

What it does: when a stall is detected, it plays a short
scripted move (back off against the direction the policy was pushing, and lift a little), then lets
the policy plan again from the new position. Until a stall is detected it does nothing at all, so
episodes without a stall run exactly as with the unmodified policy.

The second rule acts earlier, at the cause. In most failed episodes the gripper closes on nothing: the
fingers touch each other, so there is no object between them, but the policy carries on as if it were
holding the object (it has no memory and no grasp check). When the finger gap stays below `rg_gap` for
`rg_run` steps, the rule opens the gripper and lifts it. The policy then sees an open gripper above the
object, which looks like the moment before a grasp, and tries the grasp again.

Modes (--recover):
  none                         no recovery (the baseline)
  backoff                      stall rule only
  regrasp                      empty-grasp rule only
  both                         both rules
  both:still=60,rg_gap=0.002   the same with other numbers (see DEFAULTS)
"""

import numpy as np

DEFAULTS = {
    "still": 40,  # steps the gripper must stay inside the box before a stall is declared (20 steps = 1 second)
    "box": 0.02,  # side of the box in metres
    "grip": 0.002,  # the fingers must be still too (metres), unless the gripper command keeps flipping ...
    "flips": 3,  # ... at least this many times between open and close (the policy cannot decide)
    "rot": 8.0,  # and the gripper must not be rotating (degrees), e.g. while it turns a knob
    "move": 8,  # length of the scripted move in steps
    "gain": 0.5,  # size of the scripted action (1.0 is the largest action the controller accepts)
    "lift": 0.5,  # upward part of the scripted move, relative to the back-off part
    "cooldown": 24,  # steps after a recovery during which no new stall is declared
    "max_tries": 4,  # recoveries per episode
    "seed": 0,
    # empty-grasp rule
    "rg_gap": 0.003,  # finger gap in metres below which the gripper is closed on nothing (held objects: 3 mm or more)
    "rg_run": 6,  # for this many steps in a row
    "rg_move": 10,  # length of the open-and-lift move in steps
    "rg_gain": 0.6,  # upward action during that move
    "rg_cooldown": 30,  # steps after a re-grasp move during which the rule stays quiet
    "rg_max": 3,  # re-grasp moves per episode
}


class StallRecovery:
    def __init__(self, mode, suite):
        self.mode = mode.split(":")[0]
        self.p = dict(DEFAULTS)
        if ":" in mode:
            for item in mode.split(":", 1)[1].split(","):
                key, value = item.split("=")
                self.p[key] = type(DEFAULTS[key])(float(value))
        self.rng = np.random.default_rng(self.p["seed"])
        self.reset()

    def reset(self):
        """Called at the start of every episode."""
        self.tries = 0
        self.quiet_until = 0
        self.rg_tries = 0
        self.rg_quiet_until = 0

    def horizon(self, default):
        """How many actions of the next chunk to execute."""
        return default

    def is_stalled(self, trace):
        n = self.p["still"]
        if len(trace["eef"]) < n or len(trace["action"]) < n - 1:
            return False
        if float(np.ptp(np.asarray(trace["eef"][-n:]), axis=0).max()) >= self.p["box"]:
            return False  # the gripper is moving
        quat = np.asarray(trace["quat"][-n:], dtype=np.float64)
        cos_half = np.clip(np.abs(quat @ quat[0]), 0.0, 1.0)
        if float(np.degrees(2 * np.arccos(cos_half)).max()) >= self.p["rot"]:
            return False  # the gripper is rotating in place
        fingers_still = float(np.ptp(np.asarray(trace["grip"][-n:])[:, 0])) < self.p["grip"]
        commands = np.sign(np.asarray(trace["action"][-(n - 1):])[:, 6])
        dithering = int(np.sum(np.diff(commands) != 0)) >= self.p["flips"]
        return fingers_still or dithering

    def is_empty_grasp(self, trace):
        n = self.p["rg_run"]
        if len(trace["grip"]) < n:
            return False
        grip = np.asarray(trace["grip"][-n:])
        return float((grip[:, 0] - grip[:, 1]).max()) < self.p["rg_gap"]

    def step(self, step, obs, trace):
        """Called once per environment step, before the action is chosen. Returns None or an override."""
        if self.mode in ("regrasp", "both") and self.rg_tries < self.p["rg_max"] and step >= self.rg_quiet_until:
            if self.is_empty_grasp(trace):
                self.rg_tries += 1
                self.rg_quiet_until = step + self.p["rg_move"] + self.p["rg_cooldown"]
                self.quiet_until = max(self.quiet_until, self.rg_quiet_until)
                action = np.array([0, 0, self.p["rg_gain"], 0, 0, 0, -1.0], dtype=np.float32)  # lift, gripper open
                return {"clear_queue": True, "actions": [("script", action)] * self.p["rg_move"],
                        "label": f"regrasp {self.rg_tries}"}

        if self.mode not in ("backoff", "both") or self.tries >= self.p["max_tries"] or step < self.quiet_until:
            return None
        if not self.is_stalled(trace):
            return None

        n = self.p["still"]
        recent_actions = np.asarray(trace["action"][-n:])
        pushed = recent_actions[:, :3].mean(axis=0)  # where the policy has been trying to go
        if self.tries % 2 == 0 and np.linalg.norm(pushed) > 0.1:
            direction = -pushed / np.linalg.norm(pushed)  # back off against the push
        else:
            angle = self.rng.uniform(0, 2 * np.pi)  # no clear push, or backing off already failed: random sideways
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        direction = direction + np.array([0.0, 0.0, self.p["lift"]])
        direction = direction / np.linalg.norm(direction)

        gripper = 1.0 if np.mean(recent_actions[:, 6]) > 0 else -1.0  # keep holding (or keep open) as before
        action = np.concatenate([self.p["gain"] * direction, np.zeros(3), [gripper]]).astype(np.float32)

        self.tries += 1
        self.quiet_until = step + self.p["move"] + self.p["cooldown"]
        return {"clear_queue": True, "actions": [("script", action)] * self.p["move"],
                "label": f"recovery {self.tries}"}
