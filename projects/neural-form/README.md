# NEURAL FORM

FlyVis 초파리 시각계 모델의 반응으로 사람의 시각 유발 EEG 특징을 예측할 수 있는지 탐색한 프로젝트임. 공개 EEG 데이터와 사전 학습 시각 모델을 연결해 학습 및 검증 절차를 구성했음.

> 사람이 이미지를 보는 동안 기록된 EEG를 분석했음. 심상을 떠올리는 과제가 아니므로 마음속 이미지를 해독하거나 초파리와 사람의 경험이 같다고 주장하는 실험은 아님.

## 연구 질문

같은 이미지를 입력했을 때 FlyVis 시각 신경망 반응으로 사람이 그 이미지를 보는 동안의 EEG 특징을 어느 정도 예측할 수 있는지 확인하고자 했음.

```text
이미지 ──→ FlyVis 시각 모델 ──→ 투영된 신경망 특징 ──┐
                                                    ├──→ Ridge 회귀 ──→ EEG 특징 예측
이미지 ──→ THINGS-EEG2 실험 기록 ──→ EEG 특징 ─────┘
```

FlyVis 뉴런과 EEG 채널을 일대일로 대응시키지 않았음. 동일 이미지에 대한 두 데이터 표현 사이의 예측 관계를 탐색했음.

## 결과 요약

| 항목 | 결과 |
|---|---:|
| 공식 train 이미지 | 16,540장 |
| 참가자 | 10명 |
| 그룹 EEG 모델 입력 | FlyVis 반응의 512차원 고정 무작위 투영 |
| 그룹 EEG 출력 | 63채널 |
| 검증 방식 | 물체 범주를 분리한 중첩 5-fold 교차검증 |
| 평균 Pearson 상관 | 0.174 |
| 평균 R² | 0.037 |
| MSE | 모델 0.129, 평균 예측 기준선 0.134 |

현재 결과는 약한 예측 관계를 보여주는 탐색 결과임. 독립 공식 test 분할에서 평가하지 않았으며, 심상 해독 성능을 뜻하지 않음. 점수, 참가자별 결과, 그래프와 실행 설명은 [최종 실험 노트북](notebooks/NEURAL_FORM_FINAL_REPORT.ipynb)에 기록했음.

## 방법

1. THINGS-EEG2 v1.1.1 공식 train 이미지와 공개 EEG 기록을 사용했음.
2. 각 이미지를 FlyVis BoxEye와 사전 학습 flow 네트워크에 입력했음.
3. 네트워크 반응 전체를 계산한 뒤 고정 seed 무작위 투영으로 512개 특징을 만들었음. 투영 축이 개별 뉴런의 생물학적 의미를 보존한다고 가정하지 않았음.
4. 참가자별 EEG에 평균 참조와 1–40 Hz 필터를 적용하고, 자극 뒤 50–180 ms 구간의 채널 평균을 특징으로 사용했음.
5. 참가자별 채널 특징을 표준화한 뒤 이미지별 그룹 평균을 만들고, 이를 학습하는 Ridge 회귀 모델을 구성했음.
6. 같은 물체 범주가 학습과 검증에 함께 포함되지 않도록 바깥쪽 범주 단위 5-fold 검증과 안쪽 alpha 선택을 적용했음.

세부 설정과 해석상 한계는 [방법 및 해석 노트](docs/EXPERIMENT.md)에서 확인할 수 있음.

## 실행

### 환경

Python 3.9–3.12와 Linux 또는 WSL2 Ubuntu 환경을 권장함. 전체 학습에는 FlyVis가 필요하고, 실행 시간은 CPU와 GPU 환경에 따라 달라짐.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 학습

FlyVis 사전 학습 모델을 받은 뒤 전체 train 분할 학습을 시작함.

```bash
flyvis download-pretrained
bash run-full.sh
```

같은 경로에서 다시 실행하면 run 단위 EEG 체크포인트와 FlyVis 특징 캐시를 이용해 중단된 작업을 이어서 처리함. 데이터 다운로드와 전체 FlyVis 계산에는 상당한 시간, 저장 공간, 안정적인 네트워크가 필요함.

### 노트북

[최종 실험 노트북](notebooks/NEURAL_FORM_FINAL_REPORT.ipynb)은 실험 설명, 결과표, 시각화와 저장된 모델 가중치를 이용한 예측 예시를 포함함. 기록된 결과를 확인하는 데 재학습은 필요하지 않음. 전체 실험 재현에는 위 환경과 데이터 다운로드 절차가 필요함.

## 저장소 구성

```text
projects/neural-form/
├── README.md
├── requirements.txt
├── run-full.sh
├── config.py
├── src/
│   ├── full_training.py
│   ├── aggregate_group_model.py
│   ├── full_train_main.py
│   └── preprocessing.py
├── docs/
│   └── EXPERIMENT.md
└── notebooks/
    └── NEURAL_FORM_FINAL_REPORT.ipynb
```

## 데이터 및 개인정보

EEG 원본 파일, 자극 이미지 아카이브, 참가자별 예측 파일과 모델 가중치는 저장소에 포함하지 않았음. 실행 스크립트는 공개 데이터 제공처에서 필요한 파일을 내려받아 로컬 캐시에 저장하고, 결과 파일은 로컬 `results/`에 생성함. 데이터 제공자의 최신 라이선스와 이용 조건을 확인해야 함.

## 한계 및 후속 과제

- 분석한 EEG는 시각 자극을 보는 동안 기록됐으며 심상 EEG가 아님.
- FlyVis는 초파리 시각계 계산 모델이며 초파리 EEG 측정 장치가 아님.
- 512차원 무작위 투영은 계산량을 줄이기 위한 표현임. 뉴런 유형별 생물학적 설명을 제공하지 않음.
- 현재 점수는 공식 test 이미지 평가나 새로운 참가자에 대한 일반화 결과가 아님.
- 다음 단계는 분석 설정을 사전에 고정하고 공식 test 분할에서 평가하는 것임. 심상 연구로 확장하려면 별도 심상 과제 데이터와 독립 평가 설계가 필요함.

## AI 도구 사용

데이터 처리, 모델 학습, 검증 코드 구현과 오류 수정, 문서 및 그래프 정리에 AI 도구의 도움을 받았음. 연구 질문과 방향을 정하고 결과를 확인하며 해석 범위를 제한한 과정은 노트북에 기록했음. AI 도구의 구체적인 지원 범위는 최종 노트북에 정리했음.

## 참고 자료

- [THINGS-EEG2 데이터셋, NEMAR](https://nemar.org/dataset/nm000232?v=v1.1.1)
- [THINGS-EEG2 자료, OSF](https://osf.io/3jk45/)
- [FlyVis 문서](https://turagalab.github.io/flyvis/)
- [FlyVis 논문](https://www.nature.com/articles/s41586-024-07939-3)
