# HOC–HiCIL 통합 모델 설계를 위한 관련 논문

새 leaf를 학습한 분류기가 여전히 미학습인 입력을 어느 상위 노드까지 알아볼 수 있을까? 이 질문을 위해 HOC에서는 **어디에서 예측을 멈출지**를, HiCIL에서는 **새 노드가 생길 때 어떤 지식을 학습하고 유지할지**를 다룬 연구를 골랐다. 예심에서 인용한 ProHOC, HND, DHOCL, HLE에 출력 구조와 파라미터 확장 방식을 비교할 E-HND와 TCIL을 추가했다.

## HOC — 미학습 입력을 알려진 상위 노드에 배정하는 방법

| 논문 | 연도·학회 | 통합 모델에서 참고할 부분 |
|---|---|---|
| [ProHOC — Probabilistic Hierarchical Out-of-Distribution Classification via Multi-Depth Networks](hoc-prohoc-2025.md) | CVPR 2025 | 깊이별 분류 확률을 조합해 각 상위 노드에서 멈출 확률을 계산한다. 우리 세 데이터셋과 직접 연결된다. |
| [Hierarchical Novelty Detection for Visual Object Recognition](hoc-hnd-2018.md) | CVPR 2018 | 노드별로 내려갈지 판단하는 방식과, 미학습 출력을 포함해 한 번에 분류하는 방식을 같은 문제에서 비교한다. |
| [Hierarchical Novelty Detection via Fine-Grained Evidence Allocation](hoc-e-hnd-2024.md) | ICML 2024 | 각 상위 노드 아래의 미학습 범주를 명시적 출력으로 두고, 알려진 학습 샘플로 해당 출력에 줄 근거를 학습한다. |

## HiCIL — 계층 분류기를 갱신하는 방법

| 논문 | 연도·학회 | 우리 설정과 가장 가까운 부분 |
|---|---|---|
| [Online Continual Learning with Dynamic Label Hierarchies (DHOCL / HALO)](hicil-dhocl-halo-2026.md) | ICML 2026 | 형제와 상하위 범주가 새로 등장한다. 깊이별 분류기와 프로토타입으로 기존 계층 지식의 망각을 다룬다. |
| [Online Continual Learning on Hierarchical Label Expansion (HLE / PL-FMS)](hicil-hle-pl-fms-2023.md) | ICCV 2023 | 알려진 부모 아래 세부 클래스를 학습한다. 과거 샘플을 고르고 새 샘플과 섞는 방법을 비교하기 좋다. |
| [Taxonomic Class Incremental Learning (TCIL)](hicil-tcil-2023.md) | arXiv 2023, 프리프린트 | 부모에서 자식으로 전달할 파라미터와 새로 학습할 특징을 구조적으로 구분한다. |

## 두 편을 연결해서 읽는 법

먼저 **ProHOC와 HALO**를 함께 읽는다. ProHOC에 필요한 입력은 각 깊이에서 현재 알려진 클래스의 확률이다. HALO는 증분 업데이트 후 깊이별 클래스 점수를 만든다. 설계할 지점은 **새 leaf가 생겨 이 점수 분포가 바뀔 때, 상위 노드의 미학습 판단을 어떻게 유지하거나 갱신할지**다. 두 논문의 결과에서 이 결합의 성능을 미리 알 수는 없다. [ProHOC 정리](hoc-prohoc-2025.md) · [HALO 정리](hicil-dhocl-halo-2026.md)

예를 들어 Dog 아래에 Akita를 처음 학습하면, Akita는 알려진 leaf가 되고 Beagle은 여전히 Dog 아래의 미학습 품종이다. 이때 선택할 수 있는 설계는 **깊이별 점수로 ‘Dog 아래 미학습’ 확률을 다시 계산하는 방식**과 **그 범주를 나타내는 전용 출력을 학습하고 업데이트하는 방식**이다. 두 방식의 차이를 보면 head 구조와 증분 학습 목표를 함께 논의할 수 있다. [E-HND 정리](hoc-e-hnd-2024.md) · [모델 설계 결정 문서](../ideas/experiment-decisions.md)
