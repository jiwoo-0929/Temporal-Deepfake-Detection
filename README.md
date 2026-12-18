# 확산 모델의 복원 과정으로 생성 이미지 탐지하기

**고양이를 직접 찍은 사진과 AI가 그린 고양이 그림을 확산 모델에 넣으면, 어느 쪽의 수염이 복원 과정에서 더 많이 달라질까?**

우리는 완성된 한 장에서 위조 흔적을 찾는 문제를, 같은 이미지를 여러 단계에 걸쳐 복원할 때 **언제, 어디에서 변화가 생기는지** 살피는 문제로 바꿨다. 여기서 시간은 한 이미지에 적용하는 확산 단계다. 연구 대상은 실제 사진과 생성 모델이 만든 정지 이미지다. 얼굴 교체나 동영상 조작의 탐지 성능은 평가하지 않았다.

[Jiwoo Nam](https://github.com/jiwoo-0929) · [Donghyeon Kim](https://github.com/donghyeoni) 공동 연구 · 한국항공대학교 항공전자정보공학부

[공동 보고서 PDF](docs/Deepfake%20Image%20Detection%20via%20Temporal%20Attention%20Mechanism.pdf) · [아이디어와 모델](docs/research-notes.md) · [결과와 코드 검증](docs/experiments-ko.md) · [실행 안내](docs/reproduction-ko.md) · [English README](README.upstream.md)

## 우리가 세운 가설

사진의 수염과 털은 복원 중 조금씩 뭉개질 수 있다. 반대로 같은 확산 모델이 그린 그림이라면 이미 그 모델이 표현하기 쉬운 형태일 수 있다. **복원 후 두 이미지가 모두 그럴듯해 보여도, 그 지점에 도달하는 과정은 다를까?** 수염은 가설을 설명하기 위한 예시다. 실제 실험은 이미지 전체의 특징을 사용한다.

공동 보고서에서는 관찰 시점을 달리한 두 방법을 제안했다. 후속 실험에서는 복원을 시작하는 깊이를 바꿔 가며 차이를 측정했다.

| 질문 | 방법 | 관찰하는 값 |
| --- | --- | --- |
| 복원 **도중** 모델이 어떤 위치들을 함께 보는가? | TAF · Temporal Attention Features | U-Net 중간층의 단계별 어텐션 특징 |
| 복원이 **끝난 뒤**에도 잡음을 더 제거하면 무엇이 사라지는가? | TOD · Temporal Overdenoising Difference | 추가 디노이징에 따른 잠재 표현의 변화 |
| 얼마나 깊이 들어갔다가 돌아오느냐에 따라 **최종 복원**이 달라지는가? | TRE · Temporal Reconstruction Error | 서로 다른 깊이에서 복원한 잠재 표현의 차이 |

TAF와 TOD의 설계는 [보고서 2–6쪽](docs/Deepfake%20Image%20Detection%20via%20Temporal%20Attention%20Mechanism.pdf)에 있다. [원본 재현 기록](docs/REPRODUCTION.md)에 따르면 초기 실험은 완주하지 못했다. 아래 수치는 [공개된 TRE 후속 실험](results/)에서 가져왔다. TAF·TOD의 성능은 이 자료로 검증할 수 없다.

## 탐지기는 생성 사실과 모델 계열을 구별할 수 있을까?

Stable Diffusion(SD) 1.4로 복원한 결정론적 TRE의 평균 정확도는 60.5%였다. 이를 계열별로 나눠 보면 **SD 계열 3종은 78.8%, 나머지 5종은 49.5%로 약 29%p 차이가 났다.** 같은 계열인 SD 1.5를 복원에 추가해도 BigGAN 정확도는 45.5%에 머물렀다.

![단일 복원 모델을 파란 원, 두 모델을 주황 마름모로 표시했다. SD 계열은 모두 78~80%에 모이고 나머지 다섯 생성기는 40% 전후에서 56% 사이에 분포한다.](assets/generator-accuracy.svg)

*각 행은 평가 이미지의 생성기다. 파란 원은 SD 1.4로만 복원한 결과, 주황 마름모는 SD 1.4와 1.5의 특징을 결합한 결과다. 점선은 50% 기준선이다. [생성기별 수치와 AP](docs/experiments-ko.md) · [그래프 생성 코드](experiments/analyze_results.py)*

### 무엇을 바꾸면 결과가 달라졌나

GenImage의 SD 1.4 학습 풀 6만 장에서 3%를 검증에 사용했다. 각 조건에서 평가한 건수는 총 10만 건이다. 아래 평균은 생성기 8종에 같은 가중치를 준 값이다.

| 복원 방식 | 전체 평균 | SD 계열 | 나머지 5종 |
| --- | ---: | ---: | ---: |
| [A · 기록한 잡음 재사용](results/repro.json) | 57.7% | 61.1% | 55.7% |
| [B · 새 잡음 공유](results/fresh.json) | 50.1% | 50.3% | 50.0% |
| [C · 확률항 제거, η = 0](results/eta0.json) | 60.5% | 78.8% | 49.5% |
| [C+ · SD 1.4와 1.5 결합](results/ensemble.json) | 62.5% | 78.9% | 52.7% |

**A에서 C로 바꾸면** SD 계열은 약 17.6%p 올랐고, 다른 5종은 약 6.2%p 떨어졌다. 전체 평균 하나만 보면 두 집단에서 성능이 반대 방향으로 움직였다는 사실을 놓친다.

[생성기 하나씩 제외하기](results/logo.json)에서는 보지 못한 생성기의 평균 정확도가 51.7%였다. [세 클래스로 학습하기](results/threeclass.json)에서는 검증 데이터의 이진 정확도가 54.3%였다. 이 실험들만으로 임의의 이미지가 AI로 생성됐다고 판정하기는 어렵다.

## 같은 사진에서 세 가지 특징이 나오는 이유

![실제 사진 한 장에서 추출한 세 조건의 TRE. 기록한 잡음을 재사용하면 작은 수치 잔차가, 새 잡음을 쓰면 큰 변동이, 확률항을 제거하면 공간 구조가 나타난다.](assets/tre-conditions.png)

*원본 저장소의 GenImage 실제 사진 예시. 행마다 색상 범위가 다르다. 색이 나타내는 값은 잠재 채널의 평균이며 위조 위치나 탐지 확률을 뜻하지 않는다.*

- **A**는 원하는 이전 상태에 도착하도록 역산한 잡음을 그대로 쓴다. 다른 깊이에서 출발해도 같은 지점으로 돌아오므로 차이가 거의 사라진다.
- **B**는 새 난수열을 공유한다. 더 깊은 곳에서 출발할수록 더 많은 난수항을 거친다. 학습 정확도는 96.25%였지만 검증 최고치는 50.72%였다.
- **C**는 역과정의 확률항을 없앤다. 복원 깊이에 따른 차이가 남지만 그 차이가 모든 생성기에서 같은 의미를 갖지는 않았다.

[수식과 단계별 예시](docs/research-notes.md) · [원본의 수렴 분석](docs/finding-tre-collapse.md) · [후속 연구 제안](docs/follow-up.md)

## 이번 포크에서 확인한 두 가지

공개 분류기에 위치와 시점을 추적할 수 있는 텐서를 넣어 보았다. 시간 어텐션에 들어가는 첫 벡터에는 서로 다른 시점이 섞였고, 공간 가중치는 32 × 32개 위치에서 모두 **1/1,024**였다. 따라서 위 수치만으로 시공간 어텐션이 어느 위치를 학습했는지 설명할 수 없다. [검증 과정과 다음 대조 실험](docs/experiments-ko.md)에 실제 입력값과 원인을 기록했다.

```bash
git clone https://github.com/jiwoo-0929/Temporal-Deepfake-Detection.git
cd Temporal-Deepfake-Detection

# Python 3.9 이상, 추가 패키지 없이 결과 6개 검산
python3 experiments/analyze_results.py

# PyTorch와 torchvision이 있는 환경에서 CPU로 어텐션 검사
python3 -m experiments.check_attention
```

[실행 안내](docs/reproduction-ko.md)에서 데이터 준비, 특징 추출, 학습과 평가 명령을 확인할 수 있다. GenImage 원본, 추출 특징, 학습 가중치는 포함하지 않는다.

## 자료와 기여 범위

[Donghyeon Kim의 원본 저장소](https://github.com/donghyeoni/diffusion-fake-image-detection/tree/f6a0c86fe1dca0a8ef9b326d2c914bd71d78f1a3)를 포크했다. 공동 보고서의 아이디어와 원본의 재실험을 구분해 정리했다. 이 포크에는 한국어 연구 노트, 결과 검산과 시각화, CPU 검사, 특징 추출기의 `--model` 옵션을 추가했다. 기존 분류기와 결과 JSON은 보존했다. 새로 학습한 성능 수치는 없다.

| 자료 | 위치 |
| --- | --- |
| 원본 구현 및 실험 진입점 | [src](src/) · [experiments](experiments/) · [서버 스크립트](scripts/) |
| 실험 기록 | [결과 6개](results/) · [원본 재현 가이드](docs/REPRODUCTION.md) · [원본 README](README.upstream.md) |
| 초기 설계와 변경 이력 | [초기 노트북 4개](https://github.com/jiwoo-0929/Temporal-Deepfake-Detection/tree/7b7362fe922c34bed136b5486361f09438f03ba0/notebooks) · [v1.0-eta0](https://github.com/jiwoo-0929/Temporal-Deepfake-Detection/tree/v1.0-eta0) |
