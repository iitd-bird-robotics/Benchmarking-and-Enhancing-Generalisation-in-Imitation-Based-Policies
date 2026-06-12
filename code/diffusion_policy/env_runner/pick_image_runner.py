import os
import wandb
import numpy as np
import torch
import collections
import pathlib
import tqdm
import h5py
import math
import dill
import wandb.sdk.data_types.video as wv
import pybullet as p
import pybullet_data
import pybullet_utils.bullet_client as bc

# Import necessary local components
from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env.pick_sim.pick_sim_image import PickImageWrapper  # Your custom wrapper

# Robomimic imports only for file utility (env_meta from dataset)
import robomimic.utils.file_utils as FileUtils
EVAL_ROLLOUTS = 2

# NOTE: Removed EnvUtils and ObsUtils since environment is custom PyBullet now

# --------------------------------------------------------------------------
# The original create_env function is OBSOLETE for the custom PyBullet env
# --------------------------------------------------------------------------
# def create_env(env_meta, shape_meta, enable_render=True):
#     # ... logic removed ...
# --------------------------------------------------------------------------


class PickImageRunner(BaseImageRunner):
    """
    Runner for the custom PyBullet PickImageWrapper environment.
    """

    def __init__(self,
                 output_dir,
                 dataset_path,
                 shape_meta: dict,
                 n_train=10,
                 n_train_vis=3,
                 train_start_idx=0,
                 n_test=22,
                 n_test_vis=6,
                 test_start_seed=10000,
                 max_steps=400,
                 n_obs_steps=2,
                 n_action_steps=8,
                 render_obs_key='camera_image',
                 fps=10,
                 crf=22,
                 past_action=False,
                 abs_action=False,
                 tqdm_interval_sec=5.0,
                 n_envs=None,
                 eval = False
                 ):
        super().__init__(output_dir)
        self.eval = eval
        if eval:
            n_train = EVAL_ROLLOUTS
            n_test = EVAL_ROLLOUTS
            n_test_vis = EVAL_ROLLOUTS
            n_train_vis = EVAL_ROLLOUTS
            val_seeds = [0, 3, 9, 17, 41, 61, 68, 70, 98, 116, 119, 132, 136, 144, 153, 166, 175, 191, 192, 201, 216, 229, 232, 238, 241]
            pool = np.setdiff1d(np.arange(250), val_seeds)
            train_seeds = np.random.choice(pool, size=n_train, replace=False)

        if n_envs is None:
            n_envs = n_train + n_test

        dataset_path = os.path.expanduser(dataset_path)

        # NOTE: Using a placeholder FPS, since the custom env controls its own FPS.
        # This constant is only used to calculate steps_per_render.
        # Set it to a fixed value (e.g., 20) or remove if logic allows.
        sim_fps = 20
        steps_per_render = max(sim_fps // fps, 1)

        # Read environment metadata from the dataset to get env_name etc.,
        # even if we don't use it to create the environment directly.
        # env_meta = FileUtils.get_env_metadata_from_dataset(
        #     dataset_path)
        # We keep this line just to have a complete env_meta dictionary,
        # but note that the PickImageWrapper ignores this setting.
        # env_meta['env_kwargs']['use_object_obs'] = False

        rotation_transformer = None
        if abs_action:
            # NOTE: Your PickImageWrapper ignores controller_configs, but we keep
            # this logic for consistency if rotation_transformer is used.
            # env_meta['env_kwargs']['controller_configs']['control_delta'] = False
            rotation_transformer = RotationTransformer('axis_angle', 'rotation_6d')

        def pybullet_client_setup(connection_mode):
            """Helper function to create and set up PyBullet client."""
            physics_client = bc.BulletClient(connection_mode=connection_mode)
            physics_client.setAdditionalSearchPath(pybullet_data.getDataPath())
            physics_client.setGravity(0, 0, -9.81)
            return physics_client

        def env_fn():
            # 1. Setup PyBullet client for the worker process (must use GUI for rendering)
            physics_client = pybullet_client_setup(connection_mode=p.GUI)

            return MultiStepWrapper(
                VideoRecordingWrapper(
                    PickImageWrapper(
                        physics_client=physics_client,  # Pass the PyBullet client
                        seed=0,
                        shape_meta=shape_meta,
                        # render_obs_key=render_obs_key # Not needed, 'camera_image' is default
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )

        # For each process the OpenGL context can only be initialized once
        # dummy_env_fn is used for initializing spaces and must not render.
        def dummy_env_fn():
            # 1. Setup PyBullet client for dummy env (must use DIRECT/NO_GUI)
            # This is important for process initialization on some platforms.
            physics_client = pybullet_client_setup(connection_mode=p.GUI)

            return MultiStepWrapper(
                VideoRecordingWrapper(
                    PickImageWrapper(
                        physics_client=physics_client,
                        seed = 0,
                        shape_meta=shape_meta,
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )

        env_fns = [env_fn] * n_envs
        env_seeds = list()
        env_prefixs = list()
        env_init_fn_dills = list()

        # train
        with h5py.File(dataset_path, 'r') as f:
            for i in range(n_train):
                train_idx = train_start_idx + i
                enable_render = i < n_train_vis
                seed = train_idx
                if self.eval:
                    seed = train_seeds[i]
                # NOTE: The custom PyBullet env needs a full reset, NOT a state load.
                # We save the init_state from the dataset but only use the *index* # (train_idx) as the seed for reproducibility if needed, not the state array itself.
                # However, to maintain the logic of the Robomimic-style runner that
                # initializes from a fixed state, we'll keep `init_state` but it
                # will be IGNORED by your `PickImageWrapper.reset()` unless you
                # modify it to use this state.
                # Assuming your current PickImageWrapper.reset() uses random placement:
                # init_state = f[f'data/demo_{train_idx}/states'][0]

                def init_fn(env, seed=seed,
                            enable_render=enable_render):
                    # setup rendering
                    # video_wrapper
                    assert isinstance(env.env, VideoRecordingWrapper)
                    env.env.video_recoder.stop()
                    env.env.file_path = None
                    if enable_render:
                        filename = pathlib.Path(output_dir).joinpath(
                            'media', wv.util.generate_id() + ".mp4")
                        filename.parent.mkdir(parents=False, exist_ok=True)
                        filename = str(filename)
                        env.env.file_path = filename

                    # switch to init_state reset (via wrapper's internal state)
                    assert isinstance(env.env.env, PickImageWrapper)
                    # NOTE: This line is a vestige of RobomimicImageWrapper.
                    # If PickImageWrapper doesn't implement init_state logic,
                    # it will be ignored, and the env will just call reset().
                    env.env.env.seed(seed)

                env_seeds.append(seed)
                env_prefixs.append('train/')
                env_init_fn_dills.append(dill.dumps(init_fn))

        # test
        for i in range(n_test):
            seed = test_start_seed + i
            enable_render = i < n_test_vis

            def init_fn(env, seed=seed,
                        enable_render=enable_render):
                # setup rendering
                # video_wrapper
                assert isinstance(env.env, VideoRecordingWrapper)
                env.env.video_recoder.stop()
                env.env.file_path = None
                if enable_render:
                    filename = pathlib.Path(output_dir).joinpath(
                        'media', wv.util.generate_id() + ".mp4")
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    filename = str(filename)
                    env.env.file_path = filename

                # switch to seed reset
                assert isinstance(env.env.env, PickImageWrapper)
                # NOTE: Clear init_state and call seed() for a random reset
                env.env.env.seed(seed)

            env_seeds.append(seed)
            env_prefixs.append('test/')
            env_init_fn_dills.append(dill.dumps(init_fn))

        #generalisation test
        if self.eval:
            #IID
            for i in range(n_test):
                seed = 40000 + i
                enable_render = i < n_test_vis

                def init_fn(env, seed=seed,
                            enable_render=enable_render):
                    # setup rendering
                    # video_wrapper
                    assert isinstance(env.env, VideoRecordingWrapper)
                    env.env.video_recoder.stop()
                    env.env.file_path = None
                    if enable_render:
                        filename = pathlib.Path(output_dir).joinpath(
                            'media', wv.util.generate_id() + ".mp4")
                        filename.parent.mkdir(parents=False, exist_ok=True)
                        filename = str(filename)
                        env.env.file_path = filename

                    # switch to seed reset
                    assert isinstance(env.env.env, PickImageWrapper)
                    # NOTE: Clear init_state and call seed() for a random reset
                    env.env.env.seed(seed)

                env_seeds.append(seed)
                env_prefixs.append('Gen_IID/')
                env_init_fn_dills.append(dill.dumps(init_fn))

            for i in range(n_test):
                #OOD
                seed = 1000000 + i
                enable_render = i < n_test_vis

                def init_fn(env, seed=seed,
                            enable_render=enable_render):
                    # setup rendering
                    # video_wrapper
                    assert isinstance(env.env, VideoRecordingWrapper)
                    env.env.video_recoder.stop()
                    env.env.file_path = None
                    if enable_render:
                        filename = pathlib.Path(output_dir).joinpath(
                            'media', wv.util.generate_id() + ".mp4")
                        filename.parent.mkdir(parents=False, exist_ok=True)
                        filename = str(filename)
                        env.env.file_path = filename

                    # switch to seed reset
                    assert isinstance(env.env.env, PickImageWrapper)
                    # NOTE: Clear init_state and call seed() for a random reset
                    env.env.env.seed(seed)

                env_seeds.append(seed)
                env_prefixs.append('Gen_OOD/')
                env_init_fn_dills.append(dill.dumps(init_fn))

        env = AsyncVectorEnv(env_fns, dummy_env_fn=dummy_env_fn)
        # env = SyncVectorEnv(env_fns)

        # self.env_meta = env_meta
        self.env = env
        self.env_fns = env_fns
        self.env_seeds = env_seeds
        self.env_prefixs = env_prefixs
        self.env_init_fn_dills = env_init_fn_dills
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.past_action = past_action
        self.max_steps = max_steps
        self.rotation_transformer = rotation_transformer
        self.abs_action = abs_action
        self.tqdm_interval_sec = tqdm_interval_sec

    def run(self, policy: BaseImagePolicy):
        # NOTE: The run function logic is identical to RobomimicImageRunner,
        # as it operates entirely on the Gym API (reset, step) provided by the
        # vectorized env (AsyncVectorEnv).
        device = policy.device
        dtype = policy.dtype
        env = self.env

        # plan for rollout
        n_envs = len(self.env_fns)
        n_inits = len(self.env_init_fn_dills)
        n_chunks = math.ceil(n_inits / n_envs)

        # allocate data
        all_video_paths = [None] * n_inits
        all_rewards = [None] * n_inits

        for chunk_idx in range(n_chunks):
            start = chunk_idx * n_envs
            end = min(n_inits, start + n_envs)
            this_global_slice = slice(start, end)
            this_n_active_envs = end - start
            this_local_slice = slice(0, this_n_active_envs)

            this_init_fns = self.env_init_fn_dills[this_global_slice]
            n_diff = n_envs - len(this_init_fns)
            if n_diff > 0:
                this_init_fns.extend([self.env_init_fn_dills[0]] * n_diff)
            assert len(this_init_fns) == n_envs

            # init envs
            env.call_each('run_dill_function',
                          args_list=[(x,) for x in this_init_fns])

            # start rollout
            obs = env.reset()
            past_action = None
            policy.reset()

            # env_name = self.env_meta['env_name']
            pbar = tqdm.tqdm(total=self.max_steps, desc=f"Eval Pybullet Custom Pick Image {chunk_idx + 1}/{n_chunks}",
                             leave=False, mininterval=self.tqdm_interval_sec)

            done = False
            while not done:
                # create obs dict
                np_obs_dict = dict(obs)
                if self.past_action and (past_action is not None):
                    # TODO: not tested
                    np_obs_dict['past_action'] = past_action[
                                                 :, -(self.n_obs_steps - 1):].astype(np.float32)

                # device transfer
                obs_dict = dict_apply(np_obs_dict,
                                      lambda x: torch.from_numpy(x).to(
                                          device=device))

                # run policy
                with torch.no_grad():
                    action_dict = policy.predict_action(obs_dict)

                # device_transfer
                np_action_dict = dict_apply(action_dict,
                                            lambda x: x.detach().to('cpu').numpy())

                action = np_action_dict['action']
                if not np.all(np.isfinite(action)):
                    print(action)
                    raise RuntimeError("Nan or Inf action")

                # step env
                env_action = action
                if self.abs_action:
                    env_action = self.undo_transform_action(action)

                obs, reward, done, info = env.step(env_action)
                done = np.all(done)
                past_action = action

                # update pbar
                pbar.update(action.shape[1])
            pbar.close()

            # collect data for this round
            all_video_paths[this_global_slice] = env.render()[this_local_slice]
            all_rewards[this_global_slice] = env.call('get_attr', 'reward')[this_local_slice]
        # clear out video buffer
        _ = env.reset()

        # log
        max_rewards = collections.defaultdict(list)
        log_data = dict()

        for i in range(n_inits):
            seed = self.env_seeds[i]
            prefix = self.env_prefixs[i]
            max_reward = np.max(all_rewards[i])
            max_rewards[prefix].append(max_reward)
            log_data[prefix + f'sim_max_reward_{seed}'] = max_reward

            # visualize sim
            video_path = all_video_paths[i]
            if video_path is not None:
                sim_video = wandb.Video(video_path)
                log_data[prefix + f'sim_video_{seed}'] = sim_video

        # log aggregate metrics
        for prefix, values in max_rewards.items():
            name = prefix + 'mean_score'
            value = np.mean(values)
            log_data[name] = value

            name = prefix + 'task_completion_percentage'
            value = (np.sum([1 for r in values if r > 1])/len(values))*100
            log_data[name] = value

            name = prefix + 'task_completion_std_error'
            value = np.std([1 if r > 1 else 0 for r in values],ddof=1) / np.sqrt(len(values))
            log_data[name] = value

            name = prefix + 'proximity_success_percentage'
            value = (np.sum([1 for r in values if r > 0]) / len(values))*100
            log_data[name] = value

            name = prefix + 'proximity_success_std_error'
            value = np.std([1 if r > 0 else 0 for r in values], ddof=1) / np.sqrt(len(values))
            log_data[name] = value

        return log_data

    def undo_transform_action(self, action):
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            # dual arm
            action = action.reshape(-1, 2, 10)

        d_rot = action.shape[-1] - 4
        pos = action[..., :3]
        rot = action[..., 3:3 + d_rot]
        gripper = action[..., [-1]]
        rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([
            pos, rot, gripper
        ], axis=-1)

        if raw_shape[-1] == 20:
            # dual arm
            uaction = uaction.reshape(*raw_shape[:-1], 14)

        return uaction