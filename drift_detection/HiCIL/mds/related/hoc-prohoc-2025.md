# ProHOC — 깊이별 예측을 하나의 계층 분포로 결합하기

**ProHOC: Probabilistic Hierarchical Out-of-Distribution Classification via Multi-Depth Networks**

Erik Wallin, Fredrik Kahl, Lars Hammarstrand · CVPR 2025. [논문 원문](https://openaccess.thecvf.com/content/CVPR2025/papers/Wallin_ProHOC_Probabilistic_Hierarchical_Out-of-Distribution_Classification_via_Multi-Depth_Networks_CVPR_2025_paper.pdf)

## 모델은 어디에서 멈추는가?

학습 데이터는 알려진 leaf의 이미지와 계층 라벨이다. 각 깊이의 분류기는 그 깊이의 알려진 클래스를 예측한다. 추론 때 각 내부 노드에 ‘이 노드에 속하지만 알려진 자식에는 속하지 않음’이라는 선택지를 추가한다. CompProb는 다음 깊이의 확률 중 현재 노드의 알려진 자식들에게 할당된 질량을 이용한다. EntCompProb는 그 자식들 사이의 예측이 얼마나 모호한지도 엔트로피로 반영한다. 경로상의 조건부 확률을 결합해 노드별 확률을 얻고, 기대 트리 거리가 가장 작은 노드를 선택한다. [본문 3–4절 및 식 23](https://openaccess.thecvf.com/content/CVPR2025/papers/Wallin_ProHOC_Probabilistic_Hierarchical_Out-of-Distribution_Classification_via_Multi-Depth_Networks_CVPR_2025_paper.pdf)

## 실험에서 확인한 점

FGVC-Aircraft, SimpleHierImageNet, iNaturalist19에서 알려진 leaf 분류와 미학습 클래스의 상위 노드 예측을 함께 평가했다. 표 3에서 EntCompProb는 세 데이터셋 모두에서 CompProb보다 알려진 입력과 미학습 입력을 합친 균형 정확도가 높았다. 본문의 깊이별 ResNet-50 외에, 보충자료는 하나의 고정된 DINOv2 특징을 깊이별 독립 분류기에 공급한다. 통합 모델에서 특히 중요한 점은 추론에 필요한 깊이별 확률을 여러 구조로 만들 수 있다는 것이다. [본문 표 3](https://openaccess.thecvf.com/content/CVPR2025/papers/Wallin_ProHOC_Probabilistic_Hierarchical_Out-of-Distribution_Classification_via_Multi-Depth_Networks_CVPR_2025_paper.pdf) · [보충자료 표 8](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wallin_ProHOC_Probabilistic_Hierarchical_CVPR_2025_supplemental.pdf)

## 우리 설계에 가져올 질문

Dog 아래에 Akita 출력 하나를 추가하면 같은 Beagle 이미지에서도 알려진 자식의 확률 합과 엔트로피가 달라질 수 있다. 세션 전후에 두 값과 Dog에서 멈출 확률을 함께 기록하면, 오인이 깊이별 분류 점수에서 시작됐는지 추론 과정에서 커졌는지 조사할 수 있다. 원 논문은 고정된 클래스 분할에서 평가했으므로, 이 변화는 우리 실험에서 검증할 가설이다. [논문 목록](README.md)
