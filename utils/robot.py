"""Thin wrapper around a MuJoCo quadruped model.

:class:`QuadrupedModel` owns an :class:`mujoco.MjModel` / :class:`mujoco.MjData`
pair and exposes the handful of named quantities the locomotion stack needs
(base state in the body frame, joint state in a canonical order, foot contacts,
and foot velocities) without leaking raw MuJoCo indexing into the rest of the
codebase. It also caches the nominal dynamics parameters so domain
randomization can restore them on every reset.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .math_utils import projected_gravity, quat_rotate_inverse

# Canonical joint ordering used everywhere in this project. It matches the body
# declaration order of the Go1 MJCF, so ``qpos``/``qvel`` slices are contiguous.
JOINT_NAMES: tuple[str, ...] = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
FOOT_NAMES: tuple[str, ...] = ("FR", "FL", "RR", "RL")
HIP_BODY_NAMES: tuple[str, ...] = ("FR_hip", "FL_hip", "RR_hip", "RL_hip")


@dataclass
class NominalDynamics:
    """Snapshot of the dynamics parameters that domain randomization mutates."""

    body_mass: np.ndarray
    body_inertia: np.ndarray
    dof_frictionloss: np.ndarray
    dof_armature: np.ndarray
    geom_friction: np.ndarray


class QuadrupedModel:
    """Named access layer over a MuJoCo quadruped model.

    Args:
        xml_path: Path to the MJCF scene file to load.
        keyframe: Name of the keyframe that defines the nominal standing pose.
    """

    def __init__(self, xml_path: str, keyframe: str = "home") -> None:
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self._keyframe_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        if self._keyframe_id < 0:
            raise ValueError(f"Keyframe {keyframe!r} not found in {xml_path!r}")

        m = self.model
        # Joint index maps (canonical order -> qpos / qvel addresses).
        self.joint_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES], dtype=np.int32
        )
        if np.any(self.joint_ids < 0):
            missing = [n for n, i in zip(JOINT_NAMES, self.joint_ids) if i < 0]
            raise ValueError(f"Missing joints in model: {missing}")
        self.qpos_adr = np.array([m.jnt_qposadr[j] for j in self.joint_ids], dtype=np.int32)
        self.qvel_adr = np.array([m.jnt_dofadr[j] for j in self.joint_ids], dtype=np.int32)

        # Base free joint addresses (position 0:3, quaternion 3:7, dof 0:6).
        self.base_qpos_adr = 0
        self.base_qvel_adr = 0

        # Joint limits in canonical order.
        self.joint_limits = m.jnt_range[self.joint_ids].copy()  # (12, 2)

        # Actuator torque limits in canonical order (motors are 1:1 with joints).
        self.torque_limits = np.abs(m.actuator_forcerange[:, 1]).copy()

        # Foot geoms / sites / owning bodies.
        self.foot_geom_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_NAMES], dtype=np.int32
        )
        self.foot_site_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in FOOT_NAMES], dtype=np.int32
        )
        self.foot_body_ids = np.array([m.geom_bodyid[g] for g in self.foot_geom_ids], dtype=np.int32)
        self.hip_body_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in HIP_BODY_NAMES], dtype=np.int32
        )

        self.floor_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.trunk_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")

        # Bodies whose contact with the ground should terminate the episode
        # (torso + hip housings) versus merely be penalized (thighs/calves).
        foot_set = set(self.foot_body_ids.tolist())
        self.termination_body_ids = np.array(
            [self.trunk_body_id, *self.hip_body_ids.tolist()], dtype=np.int32
        )
        self.undesired_body_ids = np.array(
            [b for b in range(m.nbody) if b not in foot_set and b != 0 and b != self.trunk_body_id],
            dtype=np.int32,
        )

        # Default joint angles taken from the keyframe.
        key_qpos = m.key_qpos[self._keyframe_id].copy()
        self.default_joint_pos = key_qpos[self.qpos_adr].copy()
        self.default_base_height = float(key_qpos[2])

        self.nominal = NominalDynamics(
            body_mass=m.body_mass.copy(),
            body_inertia=m.body_inertia.copy(),
            dof_frictionloss=m.dof_frictionloss.copy(),
            dof_armature=m.dof_armature.copy(),
            geom_friction=m.geom_friction.copy(),
        )

        self._foot_vel_buf = np.zeros(6)

    # -- lifecycle ---------------------------------------------------------
    @property
    def num_joints(self) -> int:
        return len(JOINT_NAMES)

    @property
    def num_feet(self) -> int:
        return len(FOOT_NAMES)

    def reset_to_keyframe(self) -> None:
        """Reset :attr:`data` to the nominal standing keyframe."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._keyframe_id)

    def forward(self) -> None:
        """Recompute derived quantities (positions, contacts) without stepping."""
        mujoco.mj_forward(self.model, self.data)

    def restore_nominal_dynamics(self) -> None:
        """Reset all randomizable dynamics parameters to their nominal values."""
        m = self.model
        m.body_mass[:] = self.nominal.body_mass
        m.body_inertia[:] = self.nominal.body_inertia
        m.dof_frictionloss[:] = self.nominal.dof_frictionloss
        m.dof_armature[:] = self.nominal.dof_armature
        m.geom_friction[:] = self.nominal.geom_friction

    # -- base state (world frame) -----------------------------------------
    @property
    def base_pos(self) -> np.ndarray:
        return self.data.qpos[0:3].copy()

    @property
    def base_quat(self) -> np.ndarray:
        """Base orientation quaternion ``(w, x, y, z)``."""
        return self.data.qpos[3:7].copy()

    @property
    def base_height(self) -> float:
        return float(self.data.qpos[2])

    @property
    def base_lin_vel_world(self) -> np.ndarray:
        return self.data.qvel[0:3].copy()

    @property
    def base_ang_vel_world(self) -> np.ndarray:
        return self.data.qvel[3:6].copy()

    # -- base state (body frame) ------------------------------------------
    @property
    def base_lin_vel_body(self) -> np.ndarray:
        return quat_rotate_inverse(self.base_quat, self.base_lin_vel_world)

    @property
    def base_ang_vel_body(self) -> np.ndarray:
        return quat_rotate_inverse(self.base_quat, self.base_ang_vel_world)

    @property
    def projected_gravity_b(self) -> np.ndarray:
        return projected_gravity(self.base_quat)

    # -- joint state (canonical order) ------------------------------------
    @property
    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    @property
    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.qvel_adr].copy()

    @property
    def applied_torque(self) -> np.ndarray:
        """Actuator torque actually applied on the last step (canonical order)."""
        return self.data.actuator_force.copy()

    # -- feet --------------------------------------------------------------
    def foot_positions(self) -> np.ndarray:
        """World-frame positions of the four foot sites, shape ``(4, 3)``."""
        return self.data.site_xpos[self.foot_site_ids].copy()

    def foot_heights(self) -> np.ndarray:
        """World-frame z of the four foot sites, shape ``(4,)``."""
        return self.data.site_xpos[self.foot_site_ids, 2].copy()

    def foot_linear_velocities(self) -> np.ndarray:
        """World-frame linear velocity of each foot site, shape ``(4, 3)``."""
        vels = np.zeros((self.num_feet, 3))
        for i, sid in enumerate(self.foot_site_ids):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, int(sid), self._foot_vel_buf, 0
            )
            vels[i] = self._foot_vel_buf[3:6]
        return vels

    def foot_contacts(self, force_threshold: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Per-foot ground contact flags and normal-force magnitudes.

        Args:
            force_threshold: Minimum contact-normal force (N) to count as contact.

        Returns:
            Tuple ``(in_contact, forces)`` of shape ``(4,)`` each; ``in_contact``
            is boolean and ``forces`` holds the summed normal-force magnitude.
        """
        forces = np.zeros(self.num_feet)
        contact_force = np.zeros(6)
        geom_to_foot = {int(g): i for i, g in enumerate(self.foot_geom_ids)}
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            foot_idx = geom_to_foot.get(int(con.geom1), geom_to_foot.get(int(con.geom2), -1))
            if foot_idx < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, c, contact_force)
            forces[foot_idx] += float(np.linalg.norm(contact_force[:3]))
        in_contact = forces > force_threshold
        return in_contact, forces

    def bodies_in_contact_with_floor(self, body_ids: np.ndarray, force_threshold: float = 1.0) -> bool:
        """Return ``True`` if any geom of ``body_ids`` touches the floor."""
        body_set = set(int(b) for b in body_ids)
        contact_force = np.zeros(6)
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            involves_floor = con.geom1 == self.floor_geom_id or con.geom2 == self.floor_geom_id
            other = b2 if b1 == 0 else b1
            if involves_floor and other in body_set:
                mujoco.mj_contactForce(self.model, self.data, c, contact_force)
                if np.linalg.norm(contact_force[:3]) > force_threshold:
                    return True
        return False

    def undesired_floor_contact_count(self, force_threshold: float = 1.0) -> int:
        """Count distinct non-foot bodies whose geoms touch the floor.

        Used by the undesired-contact reward term to penalize dragging thighs,
        calves, hips or the torso along the ground.

        Args:
            force_threshold: Minimum contact-normal force (N) to count.

        Returns:
            Number of distinct offending bodies currently in floor contact.
        """
        body_set = set(int(b) for b in self.undesired_body_ids)
        contact_force = np.zeros(6)
        hit: set[int] = set()
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            involves_floor = con.geom1 == self.floor_geom_id or con.geom2 == self.floor_geom_id
            if not involves_floor:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            other = b2 if b1 == 0 else b1
            if other in body_set and other not in hit:
                mujoco.mj_contactForce(self.model, self.data, c, contact_force)
                if np.linalg.norm(contact_force[:3]) > force_threshold:
                    hit.add(other)
        return len(hit)

    def state_is_valid(self) -> bool:
        """Return ``True`` if the simulation state is finite and bounded."""
        return bool(
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
            and np.max(np.abs(self.data.qvel)) < 1e3
        )
