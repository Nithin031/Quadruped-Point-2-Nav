"""Interactive standing-pose tuner for the Go1 locomotion environment.

Drag sliders for Hip / Thigh / Calf (applied symmetrically to all four legs) and
watch the robot settle in a live MuJoCo viewer. Base height, roll and pitch are
reported in real time so you can dial in a clean static stance, then copy the
resulting ``DEFAULT_JOINT_POS`` straight into your config.

Why this does NOT call ``env.step()``
-------------------------------------
``env.step()`` also applies random pushes, command resampling, terminations and
domain randomization (on ``reset``). All of those fight you when you are trying
to settle a *static* pose. This tool instead drives the **exact same control
stack** the environment uses -- ``env.pd`` (PD controller) + ``env.actuator``
(actuator/torque-limit model) + ``env.robot`` (MuJoCo model/data) -- with a held
target, so the pose you settle on is the one the policy actually experiences.

Run:
    python pose_tuner.py

Requires a display (Tkinter + MuJoCo passive viewer). On a headless machine the
GUI cannot open; run this on your workstation.
"""
from __future__ import annotations

import numpy as np
import mujoco

from configs.default_config import load_config
from env.locomotion_env import Go1LocomotionEnv


# ----------------------------------------------------------------------------
# Physics core (no GUI -- fully headless-testable)
# ----------------------------------------------------------------------------
class PoseController:
    """Holds a target stance and drives the env's control stack toward it.

    A single "leg triple" ``(hip, thigh, calf)`` is broadcast to all four legs.
    The controller keeps stepping MuJoCo at the sim rate using the environment's
    PD controller and actuator model, exactly as ``env.step`` would within its
    decimation loop -- just without pushes, terminations or randomization.
    """

    def __init__(self, env: Go1LocomotionEnv, drop_height: float = 0.32) -> None:
        self.env = env
        self.robot = env.robot
        self.drop_height = drop_height

        # Nominal per-leg triple taken from the environment default.
        d = env.default_joint_pos.reshape(4, 3)
        self.hip = float(d[0, 0])
        self.thigh = float(d[0, 1])
        self.calf = float(d[0, 2])

        # Gains start at the environment's nominal PD gains.
        self.kp = float(np.asarray(env.pd.kp).reshape(-1)[0])
        self.kd = float(np.asarray(env.pd.kd).reshape(-1)[0])

        self.reset()

    # -- target -----------------------------------------------------------
    def target_vector(self) -> np.ndarray:
        """The 12-D joint target: ``[hip, thigh, calf]`` repeated per leg."""
        return np.tile([self.hip, self.thigh, self.calf], 4).astype(np.float64)

    # -- lifecycle --------------------------------------------------------
    def reset(self) -> None:
        """Deterministic clean reset (no domain randomization)."""
        self.robot.reset_to_keyframe()
        # Undo any dynamics randomization a prior env.reset() may have applied.
        if hasattr(self.robot, "restore_nominal_dynamics"):
            self.robot.restore_nominal_dynamics()
        self.env.actuator.reset()
        self.env.pd.set_gains(kp=self.kp, kd=self.kd)
        self.robot.data.qpos[2] = self.drop_height
        self.robot.data.qvel[:] = 0.0
        self.robot.data.ctrl[:] = 0.0
        self.robot.forward()

    def step_physics(self, n_substeps: int) -> None:
        """Hold the current target for ``n_substeps`` MuJoCo steps."""
        self.env.pd.set_gains(kp=self.kp, kd=self.kd)
        target = self.target_vector()
        model, data = self.robot.model, self.robot.data
        for _ in range(n_substeps):
            q = self.robot.joint_pos
            qd = self.robot.joint_vel
            data.ctrl[:] = self.env.actuator.compute_torque(target, q, qd)
            mujoco.mj_step(model, data)

    # -- readouts ---------------------------------------------------------
    def metrics(self) -> dict:
        """Current base height and body orientation."""
        data = self.robot.data
        h = float(data.qpos[2])
        qw, qx, qy, qz = (float(v) for v in data.qpos[3:7])
        roll = np.degrees(np.arctan2(2.0 * (qw * qx + qy * qz),
                                     1.0 - 2.0 * (qx * qx + qy * qy)))
        pitch = np.degrees(np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)))
        lin_speed = float(np.linalg.norm(data.qvel[0:3]))
        # Largest gap between where a joint is commanded and where it settled.
        joint_err = float(np.max(np.abs(self.robot.joint_pos - self.target_vector())))
        return {
            "height": h,
            "roll": float(roll),
            "pitch": float(pitch),
            "lin_speed": lin_speed,
            "max_joint_err": joint_err,
        }

    def settled(self, speed_tol: float = 0.01) -> bool:
        return self.metrics()["lin_speed"] < speed_tol

    # -- output -----------------------------------------------------------
    def pose_repr(self) -> str:
        """Copy-paste-ready ``DEFAULT_JOINT_POS`` as a NumPy literal."""
        v = self.target_vector()
        rows = v.reshape(4, 3)
        legs = ["FR", "FL", "RR", "RL"]  # informational only
        lines = ["DEFAULT_JOINT_POS = np.array(["]
        for name, r in zip(legs, rows):
            lines.append(f"    {r[0]:+.3f}, {r[1]:+.3f}, {r[2]:+.3f},   # {name}")
        lines.append("], dtype=np.float32)")
        return "\n".join(lines)

    def save(self, path: str = "default_joint_pos.npy") -> str:
        np.save(path, self.target_vector().astype(np.float32))
        return path


# ----------------------------------------------------------------------------
# Tkinter + MuJoCo viewer GUI
# ----------------------------------------------------------------------------
def launch_gui(drop_height: float = 0.32) -> None:
    import tkinter as tk
    from mujoco import viewer as mj_viewer

    cfg = load_config()
    env = Go1LocomotionEnv(cfg)
    ctrl = PoseController(env, drop_height=drop_height)

    # Physics per GUI frame: sim runs at 1/sim_dt Hz; we aim for ~real-time.
    substeps_per_frame = max(1, env.decimation)
    frame_ms = 16  # ~60 GUI updates / sec

    root = tk.Tk()
    root.title("Go1 Pose Tuner")
    root.geometry("380x560")

    sliders: dict[str, tk.Scale] = {}

    def add_slider(parent, label, lo, hi, init, resolution=0.01):
        frame = tk.Frame(parent)
        frame.pack(fill="x", padx=10, pady=2)
        tk.Label(frame, text=label, width=10, anchor="w").pack(side="left")
        s = tk.Scale(frame, from_=lo, to=hi, resolution=resolution,
                     orient="horizontal", length=230)
        s.set(init)
        s.pack(side="right")
        return s

    tk.Label(root, text="Joint targets (all 4 legs)",
             font=("TkDefaultFont", 10, "bold")).pack(pady=(10, 0))
    sliders["hip"] = add_slider(root, "Hip", -0.8, 0.8, ctrl.hip)
    sliders["thigh"] = add_slider(root, "Thigh", 0.0, 2.0, ctrl.thigh)
    sliders["calf"] = add_slider(root, "Calf", -2.7, -0.8, ctrl.calf)

    tk.Label(root, text="PD gains",
             font=("TkDefaultFont", 10, "bold")).pack(pady=(10, 0))
    sliders["kp"] = add_slider(root, "kp", 5.0, 80.0, ctrl.kp, resolution=1.0)
    sliders["kd"] = add_slider(root, "kd", 0.1, 5.0, ctrl.kd, resolution=0.1)

    readout = tk.Label(root, text="", justify="left", font=("TkFixedFont", 10))
    readout.pack(pady=10)

    btns = tk.Frame(root)
    btns.pack(pady=4)

    def do_reset():
        ctrl.reset()

    def do_print():
        print("\n" + ctrl.pose_repr())
        print(f"# base_height={ctrl.metrics()['height']:.3f}  "
              f"kp={ctrl.kp:.1f} kd={ctrl.kd:.2f}\n")

    def do_save():
        p = ctrl.save()
        print(f"Saved -> {p}")

    tk.Button(btns, text="Reset", command=do_reset, width=8).pack(side="left", padx=3)
    tk.Button(btns, text="Print pose", command=do_print, width=10).pack(side="left", padx=3)
    tk.Button(btns, text="Save .npy", command=do_save, width=9).pack(side="left", padx=3)

    tk.Label(root, text="Close the viewer or this window to exit.",
             fg="gray").pack(side="bottom", pady=6)

    # Launch the passive viewer (non-blocking; we drive it from our own loop).
    viewer = mj_viewer.launch_passive(ctrl.robot.model, ctrl.robot.data)

    running = {"alive": True}

    def on_close():
        running["alive"] = False
    root.protocol("WM_DELETE_WINDOW", on_close)

    def loop():
        if not running["alive"] or not viewer.is_running():
            try:
                viewer.close()
            except Exception:
                pass
            root.destroy()
            return

        # Pull slider values into the controller.
        ctrl.hip = float(sliders["hip"].get())
        ctrl.thigh = float(sliders["thigh"].get())
        ctrl.calf = float(sliders["calf"].get())
        ctrl.kp = float(sliders["kp"].get())
        ctrl.kd = float(sliders["kd"].get())

        ctrl.step_physics(substeps_per_frame)
        viewer.sync()

        m = ctrl.metrics()
        readout.config(text=(
            f"base height : {m['height']:+.3f} m\n"
            f"roll        : {m['roll']:+6.2f} deg\n"
            f"pitch       : {m['pitch']:+6.2f} deg\n"
            f"joint error : {m['max_joint_err']:+.3f} rad\n"
            f"settling    : {'yes' if m['lin_speed'] > 0.01 else 'settled'}"
        ))
        root.after(frame_ms, loop)

    root.after(frame_ms, loop)
    root.mainloop()
    env.close()


if __name__ == "__main__":
    launch_gui()