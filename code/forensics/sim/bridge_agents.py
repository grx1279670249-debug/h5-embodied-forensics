"""Synthetic platform and acquisition profiles, not hardware calibration."""
from dataclasses import dataclass
import math

MODES = {
    'survey': dict(acquisition_s=1., processing_s=.2, gain=.8, measure=False),
    'confirm': dict(acquisition_s=2., processing_s=.4, gain=1., measure=False),
    'measure': dict(acquisition_s=4., processing_s=.8, gain=1.2, measure=True),
}


@dataclass(frozen=True)
class AgentConfig:
    agent_id: str
    speed_m_s: float = 1.
    radius_m: float = .22
    camera_reach_m: float = .8
    max_range_m: float = 8.
    fov_deg: float = 85.
    navigation_failure: float = .01
    acquisition_failure: float = .02
    quality_multiplier: float = 1.
    time_multiplier: float = 1.
    pose_bias_std_m: float = .01
    position_noise_std_m: float = .012
    sensor_bias_std_m: float = .008

    def __post_init__(self):
        if self.agent_id not in {'ground','spatial'}:
            raise ValueError('only declared ground/spatial platform ids supported')
        for name,value in self.__dict__.items():
            if name == 'agent_id':
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError('invalid platform parameter: '+name)
        if min(self.speed_m_s,self.radius_m,self.camera_reach_m,self.max_range_m,self.time_multiplier) <= 0:
            raise ValueError('platform dimensions/speed must be positive')
        if not 0 < self.fov_deg < 180 or max(self.navigation_failure,self.acquisition_failure) > 1:
            raise ValueError('invalid field of view/probability')


def platforms(ids=('ground','spatial'), profile='task_conditioned') -> tuple[AgentConfig,...]:
    if profile not in {'task_conditioned','legacy_penalty','ideal'}:
        raise ValueError('unknown platform profile')
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError('nonempty distinct platforms required')
    result=[]
    for agent in ids:
        args=dict(agent_id=agent)
        if agent=='spatial':
            args.update(speed_m_s=1.5,radius_m=.25,camera_reach_m=.15,time_multiplier=1.5,
                        navigation_failure=.025,acquisition_failure=.035,quality_multiplier=.9)
        if profile=='legacy_penalty' and agent=='spatial':
            args.update(quality_multiplier=.7,time_multiplier=2.5,navigation_failure=.11)
        if profile=='ideal':
            args.update(navigation_failure=0.,acquisition_failure=0.,pose_bias_std_m=0.,
                        position_noise_std_m=0.,sensor_bias_std_m=0.)
        result.append(AgentConfig(**args))
    return tuple(result)
