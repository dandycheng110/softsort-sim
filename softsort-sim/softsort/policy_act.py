# -*- coding: utf-8 -*-
"""ACT (LeRobot) wrapper: trained on ROCm, queried one step at a time (batch size 1)."""
import math

import numpy as np

STATE_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# v3: the observation also carries the progress of the 210-step attempt.  Every demonstration starts and
# ends at the rest pose, so without it the first frame is ambiguous ("about to start" vs "already done").
OBS_NAMES = STATE_NAMES + ["phase"]
T_ATTEMPT = 210
# v1 (first try): the policy had to learn inverse kinematics from Cartesian targets -> 3/12 in a smoke test.
ENV_STATE_NAMES_V1 = ["obj_x", "obj_y", "jaw_cos", "jaw_sin", "width", "height", "dest_x", "dest_y"]
# v2 (used): goal postures from the planner's IK; the policy learns timing, path shape and the gripper.
ENV_STATE_NAMES = (["grasp_" + n for n in STATE_NAMES[:5]] + ["place_" + n for n in STATE_NAMES[:5]] +
                   ["gripper_open", "gripper_close", "gripper_release"])


def env_state_v1(req, jaw_yaw, dest_xy):
    return np.array([req["x"], req["y"], math.cos(jaw_yaw), math.sin(jaw_yaw), req["width"], req["height"],
                     dest_xy[0], dest_xy[1]], dtype=np.float32)


def env_state(info):
    """Conditioning vector from the planner output (expert.plan(...)['info'])."""
    return np.array(list(info["q_grasp"]) + list(info["q_dest"]) +
                    [info["phi_open"], info["phi_close"], info["phi_release"]], dtype=np.float32)


class ActRunner:
    def __init__(self, ckpt_dir, device="cuda"):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.torch = torch
        self.device = device
        self.policy = ACTPolicy.from_pretrained(ckpt_dir)
        self.policy.to(device)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=ckpt_dir)

    def reset(self):
        self.policy.reset()

    def step(self, q, es, t):
        torch = self.torch
        st = np.concatenate([np.asarray(q, np.float32), [np.float32(t / T_ATTEMPT)]]).astype(np.float32)
        obs = {"observation.state": torch.tensor(st)[None],
               "observation.environment_state": torch.tensor(np.asarray(es, np.float32))[None]}
        with torch.no_grad():
            batch = self.pre(obs)
            a = self.policy.select_action(batch)
            a = self.post(a)
        return a[0].detach().float().cpu().numpy()
