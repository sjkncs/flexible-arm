from gymnasium.envs.registration import register

register(
    id="HyperRedundantArm-v0",
    entry_point="envs.hyper_redundant:HyperRedundantArmEnv",
    max_episode_steps=500,
)

register(
    id="AnthropomorphicArm-v0",
    entry_point="envs.anthropomorphic:AnthropomorphicArmEnv",
    max_episode_steps=300,
)

register(
    id="BimanualSystem-v0",
    entry_point="envs.bimanual:BimanualSystemEnv",
    max_episode_steps=500,
)

register(
    id="SoftRoboticArm-v0",
    entry_point="envs.soft_robotic:SoftRoboticArmEnv",
    max_episode_steps=400,
)
