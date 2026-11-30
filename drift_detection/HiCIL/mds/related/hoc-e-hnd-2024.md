# E-HND — 부모별 미학습 범주에 예측 근거를 할당하기

**Hierarchical Novelty Detection via Fine-Grained Evidence Allocation**

Spandan Pyakurel, Qi Yu · ICML 2024. [공식 논문 및 PDF](https://proceedings.mlr.press/v235/pyakurel24a.html)

## 모델은 미학습 입력을 어떻게 표현하는가?

모든 알려진 leaf와 각 내부 노드에 대응하는 미학습 범주를 한 출력층에 둔다. 예를 들면 알려진 Poodle과 ‘Dog 아래의 미학습 품종’이 서로 다른 출력이다. 모델은 각 범주에 대한 근거의 양을 추정하고 이를 Dirichlet 분포의 파라미터로 표현한다. 추론 때는 전체 후보에서 확률이 가장 높은 것을 택한다. [본문 3.1–3.3절](https://proceedings.mlr.press/v235/pyakurel24a.html)

알려진 학습 이미지 하나를 두 조건에서 사용한다. 전체 계층에서는 정답 leaf에 강한 근거를 주고, 정답 경로의 가지를 제외한 조건에서는 해당 부모의 미학습 범주에 상대적으로 약한 근거를 주도록 서로 다른 목표 분포를 둔다. 같은 이미지를 사용해도 ‘알려진 정답’과 ‘가려진 가지의 대리 미학습 정답’에 요구하는 확신의 크기가 달라진다. [본문 3.3절, 식 7–8](https://proceedings.mlr.press/v235/pyakurel24a.html)

## 실험에서 확인한 점

TinyImageNet·CUB-200-2011 등을 포함한 네 데이터셋에서 알려진 leaf 정확도와 미학습 입력의 부모 정확도를 평가했다. 두 정확도 사이의 곡선과 알려진 정확도 50%에서의 미학습 정확도를 보고하므로, ProHOC의 고정 분할 균형 정확도와 비교하려면 같은 지표로 다시 측정해야 한다. [본문 4절](https://proceedings.mlr.press/v235/pyakurel24a.html)

## 우리 설계에 가져올 질문

새 leaf를 추가하면 기존 ‘Dog 아래 미학습’ 출력이 담당하던 범위에서 Akita만 빠져나간다. 업데이트 후 Akita에는 새 출력을, Beagle에는 기존 미학습 출력을 주는지 따로 측정해 보자. 부모별 미학습 출력을 직접 학습하는 구조와 ProHOC처럼 자식 점수로 계산하는 구조를 비교할 때 같은 세션 분할을 쓸 수 있다. [논문 목록](README.md)
