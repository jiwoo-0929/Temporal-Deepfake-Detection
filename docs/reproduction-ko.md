# 결과 검산부터 GenImage 재실험까지

[처음으로](../README.md) · [설계](research-notes.md) · [결과 해석](experiments-ko.md) · [원본 환경 기록](REPRODUCTION.md)

명령은 저장소 루트에서 실행한다. 1절은 Python 표준 라이브러리만 쓴다. 2절은 CPU 검사다. 3절부터는 CUDA 환경, 모델 가중치와 GenImage 데이터가 필요하다.

## 1. 결과 파일 6개 검산

```bash
git clone https://github.com/jiwoo-0929/Temporal-Deepfake-Detection.git
cd Temporal-Deepfake-Detection
python3 experiments/analyze_results.py
```

[검산 도구](../experiments/analyze_results.py)는 Python 3.9 이상에서 `results/`의 집계값을 읽는다. 생성기와 건수, 비율의 범위, 저장된 평균, 단일 모델 대조군, LOGO의 제외 목록을 대조한다. 결과가 맞지 않으면 오류로 종료한다. 기록된 비율은 소수 넷째 자리까지라서 평균 비교에 0.0001의 절대 오차를 허용한다.

- A·B·C·C+는 각각 100,000건이다. 생성기 평균은 차례로 약 57.7%, 50.1%, 60.5%, 62.5%다.
- LOGO의 제외 생성기 평균은 51.68%다. 세 클래스 실험의 54.30%는 검증 예측이 없어 저장된 값을 읽는다.
- `python3 experiments/analyze_results.py --svg /tmp/generator-accuracy.svg`로 [그래프](../assets/generator-accuracy.svg)를 다시 만들 수 있다.

## 2. 분류기 내부 확인

Python 3.11 또는 3.12에서 아래와 같이 별도 환경을 만든다. 호환되는 PyTorch와 torchvision이 설치돼 있으면 마지막 명령만 실행한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy<2" torch==2.3.1 torchvision==0.18.1
python -m experiments.check_attention
```

[검사 코드](../experiments/check_attention.py)는 분류기 두 개를 CPU에 만들고 무작위 가중치를 사용한다. 첫 번째 시간 블록에 전달되는 텐서를 훅으로 읽는다. 원본 동작을 고정해 둔 검사이므로 모델 구조를 바꾸면 검사 기대값도 다시 검토해야 한다.

```text
C=4  first token, actual   [0, 4096, 8192, 12288]
     first token, expected [0, 1024, 2048, 3072]
     spatial min=0.000976562, max=0.000976562
```

`actual`과 `expected`가 다른 이유는 [텐서 배치 분석](experiments-ko.md)에 있다. 이 값은 분류기에 넣은 위치 번호와 내부 가중치다.

## 3. GPU 재실험 준비

다음은 [원본 재현 기록](REPRODUCTION.md)의 CUDA 12.1 기반 환경과 [현재 명령행 인자](../experiments/extract_tre.py)를 대조한 Bash 예시다. 전체 GPU 학습은 이번 포크에서 재실행하지 않았다. 원본의 [bootstrap.sh](../scripts/bootstrap.sh)는 예전 저장소 주소와 대용량 다운로드를 포함하므로 여기서는 현재 체크아웃에서 직접 실행한다.

```bash
python3.11 -m venv "$HOME/tre-venv"
source "$HOME/tre-venv/bin/activate"
python -m pip install torch==2.3.1 torchvision==0.18.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy<2" diffusers==0.31.0 transformers==4.44.2 \
  accelerate safetensors tqdm Pillow
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'

export TRE_REPO="$PWD"
export TRE_HOME="$HOME/tre-study"
export TRE_DATA="$TRE_HOME/data"
mkdir -p "$TRE_DATA" "$TRE_HOME/weights" "$TRE_HOME/runs"
```

[GenImage](https://github.com/GenImage-Dataset/GenImage)에서 데이터를 준비한다. 아래는 [목록 생성기](../experiments/build_lists.py)가 기대하는 경로다. 생성기 이름은 `adm`, `biggan`, `glide`, `midjourney`, `sdv4`, `sdv5`, `vqdm`, `wukong`이다.

```text
$TRE_DATA/
├── sdv4/imagenet_ai_0419_sdv4/train/
│   ├── ai/
│   └── nature/
└── test_images/test/<generator>_imagenet/
    ├── ai/
    └── nature/
```

```bash
python experiments/build_lists.py
wc -l "$TRE_DATA"/lists/*.txt
```

`train.txt`는 60,000행, `test_sdv5.txt`는 16,000행, 나머지 시험 목록은 각각 12,000행이어야 한다. `ai`는 fake(1), `nature`는 real(0)이다. 특징은 목록의 0부터 시작하는 행 번호로 저장된다. 여러 서버를 쓰면 상대 경로, 클래스, 행 순서를 맞춘다.

## 4. 작은 추출부터 확인

```bash
{ head -n 2 "$TRE_DATA/lists/train.txt"; tail -n 2 "$TRE_DATA/lists/train.txt"; } \
  > "$TRE_HOME/smoke.txt"
python experiments/extract_tre.py --eta0 --batch 2 \
  --list "$TRE_HOME/smoke.txt" --out "$TRE_HOME/smoke"
find "$TRE_HOME/smoke" -name '*.pt'
```

학습 목록은 생성 이미지 뒤에 실제 사진이 이어진다. 위 명령은 양쪽에서 두 장씩 뽑는다. 출력 하나의 모양은 `(20, 4, 32, 32)`이고 자료형은 `float16`이다. 파일 읽기에 실패하면 추출기가 `SKIP`을 출력하고 영 텐서로 대신하므로 로그도 확인한다. 작은 목록은 원래 목록과 행 번호가 달라 전체 추출과 경로를 나눈다.

## 5. 복원 방식별 특징 추출과 학습

아래 함수는 한 GPU에서 순차 실행한다. 먼저 SD 1.4로 C를 실행한다. 환경 변수와 함수는 같은 Bash 세션에서 사용한다.

```bash
set -euo pipefail
generators=(adm biggan glide midjourney sdv4 sdv5 vqdm wukong)
extract_split_set() {
  local dest="$1" gen
  shift
  python experiments/extract_tre.py --list "$TRE_DATA/lists/train.txt" \
    --out "$dest/train" --batch 48 "$@"
  for gen in "${generators[@]}"; do
    python experiments/extract_tre.py --list "$TRE_DATA/lists/test_$gen.txt" \
      --out "$dest/test/$gen" --batch 48 "$@"
  done
}
train_and_score() {
  local run="$1"
  python experiments/train_eval.py --features "$TRE_HOME/$run" \
    --epochs 20 --batch 16 --lr 0.0001 --val-frac 0.03 \
    --ckpt "$TRE_HOME/weights/$run.pt" --results "$TRE_HOME/runs/$run.json"
}

sd14=CompVis/stable-diffusion-v1-4
extract_split_set "$TRE_HOME/features_eta0" --model "$sd14" --eta0
train_and_score features_eta0
```

A와 B는 별도 디렉터리를 쓴다. 기존 `.pt` 파일은 자동으로 건너뛴다. 모델이나 목록이 달라지면 새 경로를 지정한다.

```bash
extract_split_set "$TRE_HOME/features_replay" --model "$sd14"
train_and_score features_replay
extract_split_set "$TRE_HOME/features_fresh" --model "$sd14" --fresh
train_and_score features_fresh
```

- **저장 공간**은 특징 한 장에 `20 × 4 × 32 × 32 × 2 = 163,840`바이트다. 16만 장이면 순수 텐서만 약 26.2 GB다. 원본 데이터, 가중치, 파일별 저장 비용은 별도다.
- **계산량**은 `tre_batch`에서 최초 20단계와 이후 1~20단계의 합으로 역방향 U-Net 호출이 배치당 230회다. A와 C는 순방향에서 20회를 더 쓴다. B는 순방향 U-Net이 없다. [원본 가이드](REPRODUCTION.md)의 횟수와 차이가 있어 현재 반복문을 기준으로 계산했다.
- **분산 실행**은 목록마다 같은 `--nshards N`과 중복되지 않는 `--shard k`(0부터 N−1)를 할당한다. [서버 실행 예시](../scripts/)의 GPU 번호와 경로는 실제 환경에 맞춘다. `train_eval.py`는 비어 있는 평가 폴더를 건너뛰므로 결과에 8개 생성기가 모두 있는지 확인한다.

## 6. 후속 실험 세 가지

### 생성기 제외와 세 클래스 학습

이미 추출한 C 특징을 재사용한다. 이 두 실험은 시험 목록 일부를 학습에 쓰는 별도 프로토콜이다.

```bash
export TRE_FEATURES="$TRE_HOME/features_eta0/test"
for gen in adm biggan glide midjourney vqdm wukong; do
  python experiments/logo_train.py --holdout "$gen" --outdir "$TRE_HOME/runs"
done
python experiments/threeclass_train.py --outdir "$TRE_HOME/runs"
```

### 두 복원 모델 결합

원본 가이드에 적혀 있던 `--model`을 이 포크의 추출기에 연결했다. 명시하지 않으면 `SD_MODEL_ID` 환경 변수, 그다음 SD 1.4를 쓴다. `--fresh`와 `--eta0`는 동시에 선택할 수 없다. 두 모델이 같은 원본 목록을 쓰도록 한다.

```bash
extract_split_set "$TRE_HOME/features_sd15" \
  --model stable-diffusion-v1-5/stable-diffusion-v1-5 --eta0
python experiments/ensemble_train.py --mode ensemble \
  --features-a "$TRE_HOME/features_eta0" --features-b "$TRE_HOME/features_sd15" \
  --gens "${generators[@]}" --ckpt "$TRE_HOME/weights/ensemble.pt" \
  --results "$TRE_HOME/runs/ensemble.json"
```

기본 `--gens`는 SD 1.4와 1.5뿐이므로 8종을 명시했다. 두 번째 복원기 단독 대조군은 `--mode b`로 바꾸고 다른 출력 파일명을 지정한다. [Paired](../experiments/ensemble_train.py)는 한쪽 특징이 없으면 해당 건을 건너뛴다. 짝이 맞는 파일 수를 확인한다.

## 7. 재현 결과를 남길 때

원본 `results/`는 여러 실행의 메타데이터를 포함한 보관본이다. 훈련기가 내보내는 JSON은 구조가 다르므로 별도 경로에 보관한다. 예를 들어 `train_eval.py`의 생성기별 값은 최상위에 있고, 보관본에서는 `per_generator` 아래에 있다. 원본과 비교할 때 생성기별 `n`, `acc`, `ap`를 먼저 대조한다.

모델 리비전, 파일 목록과 해시, 추출 옵션, 난수 시드, 실행 환경, 최적 에포크를 함께 기록한다. 목록 추출과 데이터 분할에 쓰인 시드만으로 VAE 샘플링, 가중치 초기화, 학습 순서까지 동일해지지는 않는다.
