import time
from time import sleep

import numpy as np
import pybullet
from diffusion_policy.env.pick_sim.pick_sim_image import PickImageWrapper
from diffusion_policy.env.pick_sim.config import *
import matplotlib.pyplot as plt
import pytest

SHAPE_META = {
    'action': {'shape': (7,)},
    'obs': {
        'camera_image': {'shape': (84, 84, 3)},
        'camera_wrist_image': {'shape': (84, 84, 3)},
        'robot0_eef_pos': {'shape': (3,)},
        'robot0_eef_quat': {'shape': (4,)},
        'robot0_eef_gpos': {'shape': (2,)}
    }
}

actions_list_abs = np.array([
    [2.68229052e-02, -3.76670269e-01, -2.79130524e-01, -9.58836774e-01, 1.42169906e-01, 6.02765856e-01, 1.00000000e+00],
    [2.92087927e-02, -3.68007554e-01, -2.79677883e-01, -9.61648725e-01, 1.38784894e-01, 5.96342282e-01, 1.00000000e+00],
    [3.26299450e-02, -3.55007423e-01, -2.80219310e-01, -9.64344480e-01, 1.35091242e-01, 5.89526448e-01, 1.00000000e+00],
    [3.63019712e-02, -3.41046143e-01, -2.80880428e-01, -9.66967602e-01, 1.31412674e-01, 5.82745041e-01, 1.00000000e+00],
    [3.99080433e-02, -3.27121602e-01, -2.81554088e-01, -9.69528270e-01, 1.27706208e-01, 5.76113718e-01, 1.00000000e+00],
    [4.33424002e-02, -3.13232369e-01, -2.82240210e-01, -9.72018999e-01, 1.23969842e-01, 5.69666994e-01, 1.00000000e+00],
    [4.65742680e-02, -2.99376651e-01, -2.82938660e-01, -9.74433577e-01, 1.20202284e-01, 5.63409092e-01, 1.00000000e+00],
    [4.96007479e-02, -2.85553180e-01, -2.83649298e-01, -9.76766703e-01, 1.16402823e-01, 5.57333406e-01, 1.00000000e+00],
    [5.24295416e-02, -2.71761353e-01, -2.84371986e-01, -9.78997268e-01, 1.12568268e-01, 5.51477389e-01, 1.00000000e+00],
    [5.50718320e-02, -2.58001165e-01, -2.85106593e-01, -9.80992800e-01, 1.08677840e-01, 5.46218618e-01, 1.00000000e+00],
    [5.75427937e-02, -2.44273229e-01, -2.85852991e-01, -9.82781001e-01, 1.04741682e-01, 5.41495948e-01, 1.00000000e+00],
    [5.98611978e-02, -2.30578750e-01, -2.86611053e-01, -9.84386552e-01, 1.00768026e-01, 5.37252552e-01, 1.00000000e+00],
    [6.20414184e-02, -2.16919168e-01, -2.87380652e-01, -9.85831337e-01, 9.67635584e-02, 5.33438613e-01, 1.00000000e+00],
    [6.40952740e-02, -2.03296113e-01, -2.88161661e-01, -9.87134733e-01, 9.27337142e-02, 5.30010007e-01, 1.00000000e+00],
    [6.60329090e-02, -1.89711379e-01, -2.88953950e-01, -9.88313876e-01, 8.86829245e-02, 5.26927449e-01, 1.00000000e+00],
    [6.78632435e-02, -1.76166889e-01, -2.89757391e-01, -9.89383901e-01, 8.46148076e-02, 5.24155873e-01, 1.00000000e+00],
    [6.95942228e-02, -1.62664669e-01, -2.90571852e-01, -9.90358161e-01, 8.05323247e-02, 5.21663940e-01, 1.00000000e+00],
    [7.12300296e-02, -1.49299996e-01, -2.91452604e-01, -9.91242713e-01, 7.64898722e-02, 5.19424743e-01, 1.00000000e+00],
    [7.27540033e-02, -1.36714509e-01, -2.92783755e-01, -9.92011422e-01, 7.28467701e-02, 5.17420244e-01, 1.00000000e+00],
    [7.41757888e-02, -1.24838135e-01, -2.94529145e-01, -9.92683380e-01, 6.95644531e-02, 5.15623309e-01, 1.00000000e+00],
    [7.55030472e-02, -1.13620818e-01, -2.96284176e-01, -9.93294874e-01, 6.63424809e-02, 5.14006486e-01, 1.00000000e+00],
    [7.67381954e-02, -1.03000837e-01, -2.97831721e-01, -9.93864496e-01, 6.30250057e-02, 5.12550773e-01, 1.00000000e+00],
    [7.78826235e-02, -9.29135939e-02, -2.99183128e-01, -9.94396092e-01, 5.96217818e-02, 5.11242374e-01, 1.00000000e+00],
    [7.89413410e-02, -8.33023972e-02, -3.00349852e-01, -9.94893289e-01, 5.61416042e-02, 5.10067565e-01, 1.00000000e+00],
    [7.99208911e-02, -7.41173337e-02, -3.01343162e-01, -9.95359506e-01, 5.25923547e-02, 5.09013339e-01, 1.00000000e+00],
    [8.08282254e-02, -6.53144104e-02, -3.02173978e-01, -9.95797935e-01, 4.89810988e-02, 5.08067684e-01, 1.00000000e+00],
    [8.16701573e-02, -5.68548165e-02, -3.02852763e-01, -9.96211535e-01, 4.53141712e-02, 5.07219656e-01, 1.00000000e+00],
    [8.24530957e-02, -4.87042857e-02, -3.03389450e-01, -9.96603028e-01, 4.15972525e-02, 5.06459366e-01, 1.00000000e+00],
    [8.31829349e-02, -4.08325417e-02, -3.03793404e-01, -9.96974906e-01, 3.78354376e-02, 5.05777926e-01, 1.00000000e+00],
    [8.38650275e-02, -3.32128171e-02, -3.04073399e-01, -9.97329436e-01, 3.40332967e-02, 5.05167363e-01, 1.00000000e+00],
    [8.44844688e-02, -2.62330353e-02, -3.04289911e-01, -9.97646575e-01, 3.05030322e-02, 5.04622816e-01, 1.00000000e+00],
    [8.50404979e-02, -1.99700750e-02, -3.04469720e-01, -9.97923983e-01, 2.73251317e-02, 5.04137534e-01, 1.00000000e+00],
    [8.55392586e-02, -1.43490804e-02, -3.04619422e-01, -9.98167193e-01, 2.44645203e-02, 5.03704689e-01, 1.00000000e+00],
    [8.59864361e-02, -9.30314126e-03, -3.04744364e-01, -9.98380883e-01, 2.18895747e-02, 5.03318313e-01, 1.00000000e+00],
    [8.63872260e-02, -4.77248024e-03, -3.04848907e-01, -9.98569015e-01, 1.95718112e-02, 5.02973172e-01, 1.00000000e+00],
    [8.67463460e-02, -7.03675676e-04, -3.04936609e-01, -9.98734953e-01, 1.74855768e-02, 5.02664673e-01, 1.00000000e+00],
    [8.70680636e-02, 2.95103104e-03, -3.05010383e-01, -9.98881569e-01, 1.56077697e-02, 5.02388771e-01, 1.00000000e+00],
    [8.73562286e-02, 6.23435198e-03, -3.05072611e-01, -9.99011318e-01, 1.39175878e-02, 5.02141899e-01, 1.00000000e+00],
    [8.76143078e-02, 9.18450089e-03, -3.05125248e-01, -9.99126310e-01, 1.23963006e-02, 5.01920906e-01, 1.00000000e+00],
    [8.78454193e-02, 1.18356805e-02, -3.05169898e-01, -9.99228361e-01, 1.10270439e-02, 5.01723003e-01, 1.00000000e+00],
    [8.80523646e-02, 1.42185155e-02, -3.05207881e-01, -9.99319040e-01, 9.79463479e-03, 5.01545715e-01, 1.00000000e+00],
    [8.82376592e-02, 1.63604373e-02, -3.05240286e-01, -9.99399708e-01, 8.68540456e-03, 5.01386847e-01, 1.00000000e+00],
    [8.84035600e-02, 1.82860262e-02, -3.05268012e-01, -9.99471544e-01, 7.68704799e-03, 5.01244446e-01, 1.00000000e+00],
    [8.85520913e-02, 2.00173152e-02, -3.05291801e-01, -9.99535577e-01, 6.78848785e-03, 5.01116775e-01, 1.00000000e+00],
    [8.86850681e-02, 2.15740607e-02, -3.05312270e-01, -9.99592705e-01, 5.97975255e-03, 5.01002284e-01, 1.00000000e+00],
    [8.88041168e-02, 2.29739835e-02, -3.05329930e-01, -9.99643714e-01, 5.25186603e-03, 5.00899594e-01, 1.00000000e+00],
    [8.89106949e-02, 2.42329828e-02, -3.05345208e-01, -9.99689293e-01, 4.59674852e-03, 5.00807471e-01, 1.00000000e+00],
    [8.90061081e-02, 2.53653274e-02, -3.05358460e-01, -9.99730046e-01, 4.00712721e-03, 5.00724815e-01, 1.00000000e+00],
    [8.90915257e-02, 2.63838265e-02, -3.05369983e-01, -9.99766508e-01, 3.47645573e-03, 5.00650644e-01, 1.00000000e+00],
    [8.91679951e-02, 2.72999813e-02, -3.05380028e-01, -9.99799147e-01, 2.99884168e-03, 5.00584077e-01, 1.00000000e+00]
])

@pytest.fixture(scope="function")
def env(env_session):
    """Resets the environment for every test using the session client."""
    pybullet.resetSimulation()
    pybullet.setGravity(0, 0, -9.8)

    sim_env = PickImageWrapper(pybullet, 0, SHAPE_META)

    return sim_env

def test_env_output_keys(env):
    obs = env.reset()
    for key in SHAPE_META['obs'].keys():
        assert key in obs.keys()
        assert isinstance(obs[key], np.ndarray)

def test_env_output_shape_and_type(env):
    obs = env.reset()

    for key in SHAPE_META['obs'].keys():
        assert obs[key].shape == SHAPE_META['obs'][key]['shape']
        assert isinstance(obs[key],np.ndarray)


def test_env_output_normalised(env):
    for _ in range(2):
        obs = env.reset()
        for i in range(len(actions_list_abs)):
            for key in SHAPE_META['obs'].keys():
                assert np.min(obs[key]) >= -1 and np.max(obs[key]) <=1

            obs, reward, done, info = env.step(actions_list_abs[i])
        # print("here")

def test_env_gripper_operation(env):
    obs = env.reset()

    cur_eef_pos = obs['robot0_eef_pos']
    cur_eef_rot = np.array(np.array(pybullet.getEulerFromQuaternion(obs['robot0_eef_quat'])))/ np.pi

    close = np.array([*cur_eef_pos,*cur_eef_rot, 0])
    open = np.array([*cur_eef_pos, *cur_eef_rot, 1])

    cur_gpos = obs['robot0_eef_gpos']

    for i in range(25):
        obs, reward, done, info = env.step(close)
        assert cur_gpos[0] - obs['robot0_eef_gpos'][0] > 0
        assert cur_gpos[1] - obs['robot0_eef_gpos'][1] > 0
        cur_gpos = obs['robot0_eef_gpos']

    for i in range(25):
        obs, reward, done, info = env.step(open)
        assert cur_gpos[0] - obs['robot0_eef_gpos'][0] < 0
        assert cur_gpos[1] - obs['robot0_eef_gpos'][1] < 0
        cur_gpos = obs['robot0_eef_gpos']


def test_env_eef_rotation(env):
    obs = env.reset()
    cur_eef_pos = obs['robot0_eef_pos']

    def get_shortest_dist(target, current):
        return abs((target - current + 1.0) % 2.0 - 1.0)

    for axis_idx in range(3):
        obs = env.reset()
        start_rot = np.array(pybullet.getEulerFromQuaternion(obs['robot0_eef_quat'])) / np.pi

        # FIXED: Use a relative target to ensure the robot always has to move
        target_val = (start_rot[axis_idx] + 0.3 + 1.0) % 2.0 - 1.0

        cur_rot = start_rot.copy()
        for i in range(100):
            act_rot = cur_rot.copy()
            act_rot[axis_idx] = target_val

            prev_dist = get_shortest_dist(target_val, cur_rot[axis_idx])
            obs, reward, done, info = env.step_abs(np.array([*cur_eef_pos, *act_rot, 0]))

            cur_rot = np.array(pybullet.getEulerFromQuaternion(obs['robot0_eef_quat'])) / np.pi
            new_dist = get_shortest_dist(target_val, cur_rot[axis_idx])

            assert new_dist <= prev_dist + 0.02, f"Axis {axis_idx} moved away!"


        assert get_shortest_dist(target_val, cur_rot[axis_idx]) < 0.15

# def test_images_manual(env):


def test_env_eef_movement(env):
    obs = env.reset()
    cur_eef_rot = np.array(pybullet.getEulerFromQuaternion(obs['robot0_eef_quat'])) / np.pi

    # Axis mapping for logs
    axes = ['X', 'Y', 'Z']

    for axis_idx in range(3):
        obs = env.reset()
        start_pos = obs['robot0_eef_pos'].copy()

        target_val = start_pos[axis_idx] - 0.20

        cur_pos = start_pos.copy()
        for i in range(50):
            act_pos = cur_pos.copy()
            act_pos[axis_idx] = target_val

            prev_dist = abs(target_val - cur_pos[axis_idx])
            obs, reward, done, info = env.step_abs(np.array([*act_pos, *cur_eef_rot, 0]))

            cur_pos = obs['robot0_eef_pos']
            new_dist = abs(target_val - cur_pos[axis_idx])

            assert new_dist <= prev_dist + 0.005, f"Moved away from {axes[axis_idx]} goal"

        assert abs(target_val - cur_pos[axis_idx]) < 0.05, f"{axes[axis_idx]} failed to reach target"



def test_env_delta_movement(env):
    obs = env.reset()

    # 1. Test X-Axis Delta
    start_pos = obs['robot0_eef_pos'].copy()
    # Action: Move +0.05 in X, 0 elsewhere, Gripper same
    delta_action = np.array([0.05, 0, 0, 0, 0, 0, obs['robot0_eef_gpos'][0]])
    obs, _, _, _ = env.step(delta_action)

    assert obs['robot0_eef_pos'][0] > start_pos[0], "Robot failed to move in +X delta"

    # 2. Test Y-Axis Delta
    start_pos = obs['robot0_eef_pos'].copy()
    delta_action = np.array([0, 0.05, 0, 0, 0, 0, obs['robot0_eef_gpos'][0]])
    obs, _, _, _ = env.step_delta(delta_action)

    assert obs['robot0_eef_pos'][1] > start_pos[1], "Robot failed to move in +Y delta"


def test_env_delta_rotations(env):
    """
    Independently tests Roll, Pitch, and Yaw delta movements.
    """

    # Helper to calculate signed distance between two angles in radians
    # This handles the -pi to pi wrap-around automatically
    def get_angular_diff(target, current):
        diff = target - current
        while diff > np.pi: diff -= 2 * np.pi
        while diff < -np.pi: diff += 2 * np.pi
        return diff

    axes = ["Roll", "Pitch", "Yaw"]

    for axis_idx in range(3):
        obs = env.reset()

        # Get starting rotation in radians
        start_rot = pybullet.getEulerFromQuaternion(obs['robot0_eef_quat'])
        start_val = start_rot[axis_idx]

        # Command a significant positive delta
        # Using 0.2 (approx 36 degrees) to overcome simulation noise
        delta_val = 0.2

        # Action index: 3=Roll, 4=Pitch, 5=Yaw
        action_idx = 3 + axis_idx

        action = np.zeros(7)
        action[action_idx] = delta_val
        action[6] = obs['robot0_eef_gpos'][0]  # Keep gripper state constant

        # Step the environment
        # We step a few times to ensure the IK solver converges
        for _ in range(5):
            obs, _, _, _ = env.step_delta(action)

        # Get new rotation
        new_rot = pybullet.getEulerFromQuaternion(obs['robot0_eef_quat'])
        new_val = new_rot[axis_idx]

        # Calculate signed change
        actual_change = get_angular_diff(new_val, start_val)

        print(f"Axis {axes[axis_idx]}: Expected Delta > 0, Actual Change: {actual_change}")

        # Assertions
        # We use a small epsilon (0.01) to ignore floating point noise
        assert actual_change > 0.01, (
            f"{axes[axis_idx]} failed! "
            f"Start: {start_val:.4f}, New: {new_val:.4f}, Diff: {actual_change:.4e}"
        )

def test_reward(env):
    def crane_pick_object(p_client, robotid, objectid,env,delta=0):
        simulate(p_client,1)
        object_pos, object_ori = p_client.getBasePositionAndOrientation(objectid)
        object_ori = p_client.getEulerFromQuaternion(object_ori)
        gripper_orn = p_client.getQuaternionFromEuler([0, np.pi, object_ori[2] - np.pi / 2])
        bb_cube = p_client.getAABB(objectid, linkIndex=-1)
        x_ = (bb_cube[1][0] + bb_cube[0][0]) / 2
        y_ = (bb_cube[1][1] + bb_cube[0][1]) / 2
        z_ = (bb_cube[1][2] + bb_cube[0][2]) / 2
        s1 = [x_, y_, z_ + 0.2] + np.random.uniform(-0.05, 0.05, (3,))
        s2 = [x_+ delta, y_+delta, z_+delta]
        s3 = [x_, y_, z_ + 0.1] + np.random.uniform(-0.05, 0.05, (3,))

        assert env.reward() == 0, "incorrect reward when robot is far from cube"

        command_fingers(p_client, robotid, True)
        s1_joints = p_client.calculateInverseKinematics(robotid, ROBOT_END_EFFECTOR_INDEX, s1, gripper_orn,
                                                        JOINT_LOWER_LIMITS[:7], JOINT_UPPER_LIMITS[:7],
                                                        residualThreshold=1e-3, maxNumIterations=25)
        move_robot_to_position(p_client, robotid, s1_joints, 1)
        simulate(p_client, 1)
        while is_robot_moving(p_client, robotid, REVOLUTE_JOINTS):
            assert env.reward() == 0, "incorrect reward when robot is far from cube"
            simulate(p_client, 1)

        s2_joints = p_client.calculateInverseKinematics(robotid, ROBOT_END_EFFECTOR_INDEX, s2, gripper_orn,
                                                        JOINT_LOWER_LIMITS[:7], JOINT_UPPER_LIMITS[:7],
                                                        residualThreshold=1e-3, maxNumIterations=25)
        move_robot_to_position(p_client, robotid, s2_joints, 1)

        assert env.reward() == 0, "incorrect reward when robot is far from cube"
        simulate(p_client, 1)
        while is_robot_moving(p_client, robotid, REVOLUTE_JOINTS):

            simulate(p_client, 1)

        assert env.reward() == 1, "incorrect reward when robot is near the cube"
        command_fingers(p_client, robotid, False)
        simulate(p_client, 1)
        while is_robot_moving(p_client, robotid, PRISMATIC_JOINTS):
            simulate(p_client,  1)

        s3_joints = p_client.calculateInverseKinematics(robotid, ROBOT_END_EFFECTOR_INDEX, s3, gripper_orn,
                                                        JOINT_LOWER_LIMITS[:7], JOINT_UPPER_LIMITS[:7],
                                                        residualThreshold=1e-3, maxNumIterations=25)
        move_robot_to_position(p_client, robotid, s3_joints, 0)
        simulate(p_client,  1)
        while is_robot_moving(p_client, robotid, REVOLUTE_JOINTS):
            simulate(p_client,  1)
        assert env.reward() == 6, "incorrect reward when robot is holding the cube"
        return True

    for i in range(25):
        env._seed = i
        _ = env.reset()
        crane_pick_object(env.physics_client,env.robotId,env.cubeId,env)
        _ = env.reset()
        crane_pick_object(env.physics_client, env.robotId, env.cubeId, env, 0.01)

