---
title: "SO-101 pick and place without the leader arm"
description: "Driving an SO-101 follower arm through autonomous pick and place with two fixed USB cameras, Placo IK, and STS3215 servo feedback—no leader arm required."
permalink: /throw-the-leader-arm-away/
canonical_url: https://www.pirin.ai/insights/throw-the-leader-arm-away
og_image: /docs/images/throw-the-leader-arm-away/linkedin-og-1200x630-zk0.jpg
---

# SO-101 pick and place without the leader arm

![Cover: the SO-101 follower on the bench](/docs/images/throw-the-leader-arm-away/fresh_bench_action_zk0.jpg)

To record data on an SO-101 you normally need two arms, the leader and the follower. You clamp both to the table and calibrate them, and then you sit there holding the leader while the follower repeats the same pick and place, sometimes for hours. When a grasp misses you put the cube back, delete that episode, and do it again.

This week I wanted to see if we can skip that. I told the agent on my bench: "I don't want to mess with the leader. I expect you as a frontier model to be the teleoperator when needed autonomously based on my guidance."

I left the leader arm where it was. Instead, the follower arm was driven by an agent I ran in Google Antigravity with the robotics plugins, on Gemini 4 Neon. The bench has two fixed USB cameras, one looking down from above and one in front.

<video controls preload="metadata" playsinline src="/docs/images/throw-the-leader-arm-away/zk0_so101_autonomous_pick_place_watermarked_16x9.mp4" style="max-width: 100%; height: auto;"></video>

## Calibration

The first thing the agent had to do was calibrate the overhead camera to the arm. It moved the arm through 8 different poses. For each pose it used forward kinematics to work out where the gripper tip should be, and compared that with where the tip showed up in the image. The mean reprojection error was 11.46 px, and in the wave test after that the joint tracking stayed within 0.97°.

![Overhead camera view with the 8-pose calibration points marked](/docs/images/throw-the-leader-arm-away/calib_overlay_refined_zk0.jpg)

## The pick and place

Then I gave it the task: "Pick the cube and place it next to the bottle."

It found the cube in the top camera and planned a top down approach using Placo inverse kinematics. The first attempt to center on the cube was off. The SO-101 gripper is not symmetric, because one jaw is fixed and the other one moves, and the reference point in the model is on the fixed jaw. So when the agent centered the gripper body over the cube, the gripper bumped it. The fix was to move the target 2.2 cm back along the arm. With that offset the fixed jaw goes behind the cube and the moving jaw closes over it. After that the grasp held, and the cube went down next to the bottle. The clip of that run is 39.7 seconds.

![The gripper holding the cube in mid-air, front and top camera views](/docs/images/throw-the-leader-arm-away/pnp_v2_place_hover_zk0.jpg)

![The cube set down next to the bottle, front and top camera views](/docs/images/throw-the-leader-arm-away/pnp_smooth_done_zk0.jpg)

## Hard vs squishy

Then I asked the agent:

"Since part of the solution in real life involved getting a sense of the texture and material of the object being grasped (hard vs squishy), would the trainer include the steps so the student model learns to do that? Or the student will simply learn to repeat the steps from camera views but will have no idea if it is grasping a hard or soft object?"

If the dataset has only the camera frames and the joint angles, the model learns where the gripper moved, but from that it cannot tell if it is holding a sponge or a bottle.

So our recorder leaves the standard LeRobot v3.0 fields as they are, and SmolVLA, ACT, Diffusion Policy and the other common policies can still read the data. And next to them it saves extra columns from the STS3215 servos, which are effort, current, velocity, tracking error, temperature and voltage. All of these come from the servos in one 15-byte read on every tick. We also add labels for the 3T stack: the subgoal, the phase, and if the episode was a recovery after a missed grasp. Later I want to add touch sensors on the fingertips, but for now we use the servo feedback, and we use objects that don't break, like sponges and bottles.

We record at 20 Hz. The overhead camera gave a shifted image on the first frames after it opened, and that moved the calibration by about 107 px. Now we discard the first 8 frames. The live capture also runs in a separate process without the big model libraries, and the data is packed into LeRobot files only after the arm is parked. When we measured the rate it was 19.96 Hz.

## Why no wrist camera

I prefer not to use a wrist camera. In real life it is easy for it to bump into objects, or get dirty, or get blocked. I also don't want to depend on the exact position of the cameras. If two camera angles are good enough for a human teleoperator to use and operate with, then they should be enough for the software. So we are using two fixed cameras that can be placed wherever it is convenient, together with the feedback from the motors.

## Safety

I asked the agent to be very careful not to knock anything off the table.

Before the arm moves, we check every waypoint against the edges of the table and the zones around the other objects. The collision guard needed some tuning. These servos sag under gravity, and in free space the tracking lag reached about 16.9° at low load, so a guard that only looks at the tracking error would stop the arm again and again. The guard we use looks at the load, the current and the tracking error together, and it only stops the arm when they agree for three ticks in a row. The wrist rotation is limited to ±165°, so the wires inside cannot be torn.

After each episode the arm goes to a rest pose and the torque is turned off. A user level systemd hook does the same thing when the computer shuts down, and with the torque off in the rest pose the servos read 0% load and 0 mA, at 24 to 25 °C.

![The arm in its rest pose with torque off, front and top camera views](/docs/images/throw-the-leader-arm-away/rest_zero_torque_check_zk0.jpg)

There is also a privacy check before anything gets uploaded. A script looks for tokens, local paths, serial numbers and emails in the files, and the sampled frames are checked for faces. If something looks wrong, the episode stays on the machine. Sometimes the face detector flags our own white printed arm, but I prefer to keep a good episode private than to publish one with a person in it.

## Next steps

The frontier model that drove the arm in this session runs in the cloud. For the robot itself, I want small models that run locally on it. We have not trained a student model on the data from this bench yet, that is the next step.

This work goes into zk0, our open source project (Apache-2.0) for autonomous personal robots: the 3T software, with a Planner, a Navigator and a Driver, and for hardware we can build and source locally for about the price of a PC. The guide for this bench is in a pull request that is still open for review: https://github.com/ivelin/zk0/pull/1

More about zk0 is at https://zk0.bot.
