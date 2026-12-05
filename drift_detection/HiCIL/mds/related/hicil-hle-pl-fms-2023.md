# HLE / PL-FMS — 부모 범주를 세분화할 때 과거 샘플을 재사용하기

**Online Continual Learning on Hierarchical Label Expansion**

Byung Hyun Lee, Okchul Jung, Jonghyun Choi, Se Young Chun · ICCV 2023. HLE는 문제 설정이고 PL-FMS는 제안 학습법이다. [논문 원문](https://openaccess.thecvf.com/content/ICCV2023/papers/Lee_Online_Continual_Learning_on_Hierarchical_Label_Expansion_ICCV_2023_paper.pdf)

## 어떤 클래스가 어떤 순서로 등장하는가?

먼저 큰 범주를 학습하고 이후 그 아래에 세부 라벨이 등장한다. 논문은 같은 깊이에서 세부 클래스가 늘어나는 경우와, 뒤의 태스크에서 더 깊은 라벨이 등장하는 경우를 다룬다. 테스트에서는 태스크 ID가 주어지지 않는다. 우리 세션 중 이미 아는 Dog 아래에 Akita를 추가하는 경우와 가깝다. 처음 보는 부모와 leaf를 같은 전체 경로로 받는 경우에는 감독 조건이 달라진다. [본문 3절 및 그림 2](https://openaccess.thecvf.com/content/ICCV2023/papers/Lee_Online_Continual_Learning_on_Hierarchical_Label_Expansion_ICCV_2023_paper.pdf)

## 제안한 업데이트 방식

PL은 일부 깊이에만 정답이 있는 샘플에 대해 다른 깊이의 예측을 활용한다. 이 의사 라벨과 실제 라벨을 이용해, 제한된 메모리에서 새 샘플을 받을 때 어떤 기존 샘플을 제거할지 정한다. FMS는 새 클래스가 처음 등장한 직후에는 그 클래스의 스트림 샘플을 배치에 적게 포함하고, 시간이 지나면서 포함 확률을 높인다. 비워 둔 자리는 메모리 샘플로 채운다. [본문 4절, 그림 3 및 식 4](https://openaccess.thecvf.com/content/ICCV2023/papers/Lee_Online_Continual_Learning_on_Hierarchical_Label_Expansion_ICCV_2023_paper.pdf)

## 실험에서 확인한 점

CIFAR100, Stanford Cars, ImageNet-Hier100에서의 단일 깊이 확장과 iNaturalist-19에서의 다중 깊이 확장을 평가했다. 평가 대상은 스트림을 학습하면서 각 계층의 클래스를 얼마나 잘 분류하는지다. 같은 iNaturalist-19를 쓰더라도 HLE의 라벨 공개 순서와 우리의 ProHOC 기반 클래스 분할은 별도로 정의해야 한다. [본문 5절](https://openaccess.thecvf.com/content/ICCV2023/papers/Lee_Online_Continual_Learning_on_Hierarchical_Label_Expansion_ICCV_2023_paper.pdf)

## 우리 설계에 가져올 질문

새 leaf의 전체 경로가 주어지므로 그 샘플의 부모 라벨은 직접 사용할 수 있다. 같은 모델과 replay 예산에서 무작위 샘플링과 가지별 균형 샘플링을 비교해 보자. 기존 형제의 정확도와 그 부모 아래 미학습 샘플의 상위 노드 정확도를 함께 보면 메모리 구성이 두 판단에 미치는 영향을 구분할 수 있다. [논문 목록](README.md)
