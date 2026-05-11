"""Gym environment registration"""

from gymnasium.envs.registration import register
import gymnasium as gym

import os

# Save users from having to separately import gym
def make(*args, **kwargs):
    return gym.make(*args, **kwargs).env.env

def register_pddl_env(name, is_test_env, other_args):
    dir_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "pddl")
    domain_file = os.path.join(dir_path, "{}.pddl".format(name.lower()))
    gym_name = name.capitalize()
    problem_dirname = name.lower()
    if is_test_env:
        gym_name += 'Test'
        problem_dirname += '_test'
    problem_dir = os.path.join(dir_path, problem_dirname)
    register(
        id='PDDLEnv{}-v0'.format(gym_name),
        entry_point='pddlgym.core:PDDLEnv',
        kwargs=dict({'domain_file' : domain_file, 'problem_dir' : problem_dir,
                     **other_args}),
    )

for env_name, kwargs in [
        ('MazeNamo', {'operators_as_actions': True, 'dynamic_action_space': True}),
        ('DifficultLogistics', {'operators_as_actions': True, 'dynamic_action_space': True}),
        ('SokomindPlus', {'operators_as_actions': True, 'dynamic_action_space': True}),
]:
    other_args = {
        "raise_error_on_invalid_action": False,
    }
    kwargs.update(other_args)
    for is_test in [False, True]:
        register_pddl_env(env_name, is_test, kwargs)

# MazeNamoMulti uses underscore in the domain filename so it's registered directly.
_pddl_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "pddl")
_multi_kwargs = {
    'operators_as_actions': True,
    'dynamic_action_space': True,
    'raise_error_on_invalid_action': False,
}
register(
    id='PDDLEnvMazenamomulti-v0',
    entry_point='pddlgym.core:PDDLEnv',
    kwargs={
        'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
        'problem_dir': os.path.join(_pddl_dir, 'mazenamo_multi'),
        **_multi_kwargs,
    },
)
register(
    id='PDDLEnvMazenamomultiTest-v0',
    entry_point='pddlgym.core:PDDLEnv',
    kwargs={
        'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
        'problem_dir': os.path.join(_pddl_dir, 'mazenamo_multi_test'),
        **_multi_kwargs,
    },
)
# Size-specific registrations
for _sz in [10, 12, 15]:
    _tag = f"{_sz}x{_sz}"
    register(
        id=f'PDDLEnvMazenamomulti{_tag}-v0',
        entry_point='pddlgym.core:PDDLEnv',
        kwargs={
            'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
            'problem_dir': os.path.join(_pddl_dir, f'mazenamo_multi_{_tag}'),
            **_multi_kwargs,
        },
    )
    register(
        id=f'PDDLEnvMazenamomulti{_tag}Test-v0',
        entry_point='pddlgym.core:PDDLEnv',
        kwargs={
            'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
            'problem_dir': os.path.join(_pddl_dir, f'mazenamo_multi_{_tag}_test'),
            **_multi_kwargs,
        },
    )

# Expert-tier registrations (high ExtraHeavy density)
for _sz in [12]:
    _tag = f"{_sz}x{_sz}expert"
    register(
        id=f'PDDLEnvMazenamomulti{_tag}-v0',
        entry_point='pddlgym.core:PDDLEnv',
        kwargs={
            'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
            'problem_dir': os.path.join(_pddl_dir, f'mazenamo_multi_{_tag}'),
            **_multi_kwargs,
        },
    )
    register(
        id=f'PDDLEnvMazenamomulti{_tag}Test-v0',
        entry_point='pddlgym.core:PDDLEnv',
        kwargs={
            'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
            'problem_dir': os.path.join(_pddl_dir, f'mazenamo_multi_{_tag}_test'),
            **_multi_kwargs,
        },
    )

# Expert2-tier registrations (moderate EH density, easier to generate)
for _sz in [12]:
    _tag = f"{_sz}x{_sz}expert2"
    register(
        id=f'PDDLEnvMazenamomulti{_tag}-v0',
        entry_point='pddlgym.core:PDDLEnv',
        kwargs={
            'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
            'problem_dir': os.path.join(_pddl_dir, f'mazenamo_multi_{_tag}'),
            **_multi_kwargs,
        },
    )
    register(
        id=f'PDDLEnvMazenamomulti{_tag}Test-v0',
        entry_point='pddlgym.core:PDDLEnv',
        kwargs={
            'domain_file': os.path.join(_pddl_dir, 'mazenamo_multi.pddl'),
            'problem_dir': os.path.join(_pddl_dir, f'mazenamo_multi_{_tag}_test'),
            **_multi_kwargs,
        },
    )
