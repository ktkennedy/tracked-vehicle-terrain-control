"""궤도 차량과 토양의 파라미터.

모든 값은 **가정값**이다. 실측값이 아니고, 특정 차량의 제원도 아니다. 결과를 실제 차의 성능으로 읽으면 안 된다.

차량: 중형 궤도 차량(질량 15 t, 접지 길이 3.4 m, 궤도 간격 2.6 m) 규모로 잡았다.
토양: 'theory' 는 처음에 믿는 흙(제어기의 모델), 'real' 은 플랜트가 쓰는 흙(더 무르고 횡 저항이 큼), 'sand' 는 마른 모래.
      식의 꼴은 Mohr-Coulomb 한계와 Janosi-Hanamoto 전단 관계이고, 값은 이 규모의 접지압(수십 kPa)에 맞춘 가정이다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict

G = 9.81


@dataclass(frozen=True)
class TrackedParams:
    """궤도 차량 한 대 (모두 가정값)."""
    name: str
    m: float              # 질량 [kg]
    Iz: float             # 요 관성 [kg m^2] (차체를 6 m x 3.2 m 직육면체로 본 값)
    B: float              # 좌우 궤도 중심 간격 [m]
    L: float              # 궤도 접지 길이 [m]
    b: float              # 궤도 폭 [m]
    r_s: float            # 스프로킷 반지름 [m] (궤도 속도 u = r_s * omega)
    u_max: float          # 궤도 속도 한계 [m/s] (앞뒤 모두)
    du_max: float         # 궤도 속도 변화율 한계 [m/s^2] (구동계)
    body_length: float    # 그림용 차체 길이 [m]
    body_width: float     # 그림용 차체 폭 [m]
    n_seg: int = 6        # 횡 마찰을 적분할 때 궤도 길이를 나누는 조각 수 (40 조각과 정상 선회 요레이트 2 % 안쪽)
    v_eps: float = 0.5    # 미끄럼률 분모의 저속 정규화 속도 [m/s] (저속 특이점 처리)
    v_lat: float = 0.1    # 횡 마찰 부호 함수를 tanh(v / v_lat) 로 매끄럽게 할 속도 [m/s]
    g: float = G

    @property
    def W(self) -> float:
        """차 전체 무게 [N]."""
        return self.m * self.g

    @property
    def W_track(self) -> float:
        """궤도 한 줄이 받는 하중 [N] (좌우 같다고 가정)."""
        return 0.5 * self.m * self.g

    @property
    def A(self) -> float:
        """궤도 한 줄의 접지 면적 [m^2]."""
        return self.b * self.L

    @property
    def p_mean(self) -> float:
        """평균 접지압 [Pa]."""
        return self.W_track / self.A

    def with_(self, **changes: Any) -> "TrackedParams":
        return replace(self, **changes)


@dataclass(frozen=True)
class SoilParams:
    """토양 (모두 가정값). tau_max = c + p tan(phi), tau = tau_max (1 - exp(-j / K))."""
    name: str
    c: float              # 점착력 [Pa]
    phi: float            # 내부 마찰각 [rad]
    K: float              # 전단 변형 계수 [m]
    mu_t: float           # 횡 저항 계수 (궤도가 옆으로 끌릴 때) [-]
    f_r: float            # 주행 저항 계수 [-] (구름·다짐 저항을 하나로)

    def with_(self, **changes: Any) -> "SoilParams":
        return replace(self, **changes)


def tracked_medium() -> TrackedParams:
    """중형 궤도 차량 (가정값). 15 t, L/B = 1.31."""
    m = 15000.0
    return TrackedParams(name="tracked_medium", m=m, Iz=m * (6.0 ** 2 + 3.2 ** 2) / 12.0, B=2.6, L=3.4, b=0.5,
                         r_s=0.33, u_max=8.0, du_max=3.0, body_length=6.0, body_width=3.2)


SOILS: Dict[str, SoilParams] = {
    # 제어기의 모델이 가정하는 흙 (다져진 점토질, 가정값)
    "theory": SoilParams("theory", c=12e3, phi=math.radians(20.0), K=0.025, mu_t=0.45, f_r=0.04),
    # 플랜트가 쓰는 흙: 점착력·마찰각이 낮고 더 많이 밀리며(K 큼) 횡 저항이 크다 (가정값)
    "real": SoilParams("real", c=8e3, phi=math.radians(16.0), K=0.045, mu_t=0.55, f_r=0.06),
    # 마른 모래 (가정값)
    "sand": SoilParams("sand", c=1e3, phi=math.radians(30.0), K=0.05, mu_t=0.5, f_r=0.08),
}

VEHICLES = {"tracked_medium": tracked_medium}


def get_vehicle(name: str) -> TrackedParams:
    if name not in VEHICLES:
        raise KeyError(f"모르는 궤도 차량 '{name}' (있는 것: {sorted(VEHICLES)})")
    return VEHICLES[name]()


def get_soil(name: str) -> SoilParams:
    if isinstance(name, SoilParams):
        return name
    if name not in SOILS:
        raise KeyError(f"모르는 토양 '{name}' (있는 것: {sorted(SOILS)})")
    return SOILS[name]


__all__ = ["TrackedParams", "SoilParams", "tracked_medium", "SOILS", "VEHICLES", "get_vehicle", "get_soil", "G"]
