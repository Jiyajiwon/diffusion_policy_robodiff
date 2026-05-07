"""
Replay recorded joint-space demo actions on real UR5e without policy inference.

Usage:
python replay_real_robot.py \
  -d <replay_buffer.zarr_path> \
  -o <output_dir> \
  --robot_ip <robot_ip> \
  --episode 0 \
  --frequency 5

python replay_real_robot.py \
  -d data/demos/replay_buffer.zarr \
  -o data/replay_test \
  --robot_ip 223.195.39.198 \
  --episode 49 \
  --frequency 5 \
  --max_duration 5 \
  --max_joint_delta 0.02 \
  --start_tolerance 0.2
"""

import time
import json
import click
import numpy as np
import zarr
from multiprocessing.managers import SharedMemoryManager

from diffusion_policy.real_world.real_env import RealEnv
from diffusion_policy.common.precise_sleep import precise_wait


@click.command()
@click.option("--dataset", "-d", required=True, help="Path to replay_buffer.zarr")
@click.option("--output", "-o", required=True, help="Output directory for replay recording")
@click.option("--robot_ip", "-ri", required=True, help="UR robot IP")
@click.option("--episode", "-e", default=0, type=int, help="Episode index to replay")
@click.option("--frequency", "-f", default=5.0, type=float, help="Replay frequency. Start low, e.g. 5Hz")
@click.option("--command_latency", "-cl", default=0.01, type=float)
@click.option("--max_joint_delta", default=0.02, type=float,
              help="Max joint change per replay step in rad. Start with 0.01~0.02")
@click.option("--start_tolerance", default=0.2, type=float,
              help="Abort if current joints differ from first replay action by more than this rad")
@click.option("--max_duration", default=5.0, type=float,
              help="Max replay duration in seconds for safety")
@click.option("--force_gripper_close_sec", default=0.0, type=float,
              help="Force gripper close for first N seconds. 0 disables")
@click.option("--move_to_start_sec", default=5.0, type=float,
              help="Seconds to move from current joints to first replay joints before replay")

def main(
    dataset,
    output,
    robot_ip,
    episode,
    frequency,
    command_latency,
    max_joint_delta,
    start_tolerance,
    max_duration,
    force_gripper_close_sec,
    move_to_start_sec,
):
    dt = 1.0 / frequency

    # Camera configs: keep same as demo collection
    configs = [
        json.load(open("diffusion_policy/real_world/realsense_config/455_front.json")),
        json.load(open("diffusion_policy/real_world/realsense_config/515_wrist.json")),
    ]

    # 1. Load replay action
    root = zarr.open(dataset, mode="r")
    actions_all = root["data/action"][:]          # expected shape: (T, 7)
    episode_ends = root["meta/episode_ends"][:]

    start = 0 if episode == 0 else int(episode_ends[episode - 1])
    end = int(episode_ends[episode])

    replay_actions = actions_all[start:end].astype(np.float64)

    # max_steps = min(len(replay_actions), int(max_duration * frequency))
    max_steps = len(replay_actions)

    replay_actions = replay_actions[:max_steps]

    print("Replay episode:", episode)
    print("Replay range:", start, "~", end)
    print("Replay action shape:", replay_actions.shape)
    print("Replay duration limit:", max_duration, "sec")
    print("Max joint delta per step:", max_joint_delta, "rad")
    print("Start tolerance:", start_tolerance, "rad")

    if replay_actions.shape[1] != 7:
        raise RuntimeError(f"Expected action shape (T, 7), got {replay_actions.shape}")

    with SharedMemoryManager() as shm_manager:
        with RealEnv(
            output_dir=output,
            robot_ip=robot_ip,
            frequency=frequency,
            obs_image_resolution=(640, 480),
            obs_float32=True,
            init_joints=False,
            enable_multi_cam_vis=False,
            record_raw_video=False,
            rolling_action_buffer=True,
            action_mode="joint",
            camera_serial_numbers=["213622300862", "f1480831"],
            camera_configs=configs,
            thread_per_video=1,
            video_crf=21,
            shm_manager=shm_manager,
        ) as env:

            print("Waiting for RealSense / robot...")
            time.sleep(3.0)

            obs = env.get_obs()
            current_joints = obs["arm_joint_pos"][-1].astype(np.float64)
            first_joints = replay_actions[0, :6]

            joint_diff = first_joints - current_joints
            max_diff = np.max(np.abs(joint_diff))

            print("Current joints:", current_joints)
            print("First replay joints:", first_joints)
            print("Joint diff:", joint_diff)
            print("Max abs joint diff:", max_diff)

            # 2. Always move to the exact first replay joint pose before replay
            print("\nMoving robot to the first replay joint pose...")
            move_steps = max(1, int(move_to_start_sec * frequency))

            start_q = current_joints.copy()
            target_q = first_joints.copy()
            gripper_start = replay_actions[0, 6]

            move_t_start = time.monotonic()

            for i in range(move_steps):
                alpha = (i + 1) / move_steps

                # Smoothstep interpolation: smoother than linear
                alpha_smooth = alpha * alpha * (3 - 2 * alpha)

                interp_q = (1 - alpha_smooth) * start_q + alpha_smooth * target_q

                move_action = np.concatenate([
                    interp_q,
                    [gripper_start]
                ]).astype(np.float64)

                t_cycle_end = move_t_start + (i + 1) * dt
                timestamp = time.time() + command_latency

                env.exec_actions(
                    actions=[move_action],
                    timestamps=[timestamp],
                    obs_actions=[move_action],
                )

                precise_wait(t_cycle_end)

            # Let robot settle
            time.sleep(0.5)

            # Confirm current pose after move
            obs = env.get_obs()
            current_joints = obs["arm_joint_pos"][-1].astype(np.float64)
            joint_diff = first_joints - current_joints
            max_diff = np.max(np.abs(joint_diff))

            print("After move current joints:", current_joints)
            print("Target first joints:", first_joints)
            print("After move max abs diff:", max_diff)

            if max_diff > start_tolerance:
                print("\nWARNING: robot is still not exactly at replay start pose.")
                print("Continuing anyway, but replay may differ from demo.")
            else:
                print("Reached replay start pose.")

            cmd = input("\nPress Enter to start replay, or type q then Enter to quit: ")
            if cmd.lower().strip() == "q":
                print("Exiting.")
                return

            # 3. Start recording episode
            start_delay = 1.0
            eval_t_start = time.time() + start_delay
            t_start = time.monotonic() + start_delay

            env.start_episode(eval_t_start)
            precise_wait(eval_t_start, time_func=time.time)
            print("Replay started!")

            prev_action = replay_actions[0].copy().astype(np.float64)

            force_close_steps = int(force_gripper_close_sec * frequency)

            try:
                for i, desired_action in enumerate(replay_actions):
                    t_cycle_end = t_start + (i + 1) * dt
                    t_command_target = t_cycle_end + command_latency

                    desired_action = desired_action.copy()

                    # 4. Joint delta clipping
                    joint_delta = desired_action[:6] - prev_action[:6]
                    joint_delta = np.clip(
                        joint_delta,
                        -max_joint_delta,
                        max_joint_delta,
                    )

                    safe_action = desired_action.copy()
                    safe_action[:6] = prev_action[:6] + joint_delta

                    # Gripper convention from Mello:
                    # 1 = open, -1 = closed
                    safe_action[6] = desired_action[6]

                    if i < force_close_steps:
                        safe_action[6] = -1

                    timestamp = t_command_target - time.monotonic() + time.time()

                    env.exec_actions(
                        actions=[safe_action],
                        timestamps=[timestamp],
                        obs_actions=[safe_action],
                    )

                    if i % int(max(1, frequency)) == 0:
                        print(
                            f"step {i}/{len(replay_actions)} | "
                            f"safe_action[:6]={safe_action[:6]} | "
                            f"gripper={safe_action[6]}"
                        )

                    prev_action = safe_action.copy()
                    precise_wait(t_cycle_end)

            except KeyboardInterrupt:
                print("KeyboardInterrupt: stopping replay")

            finally:
                print("Ending episode...")
                try:
                    env.end_episode()
                except Exception as e:
                    print("env.end_episode failed:", e)

                # Optional stop calls. Names may differ depending on your robot wrapper.
                try:
                    env.robot.rtde_c.servoStop()
                except Exception as e:
                    print("servoStop skipped/failed:", e)

                try:
                    env.robot.rtde_c.speedStop()
                except Exception as e:
                    print("speedStop skipped/failed:", e)

                print("Replay finished.")


if __name__ == "__main__":
    main()