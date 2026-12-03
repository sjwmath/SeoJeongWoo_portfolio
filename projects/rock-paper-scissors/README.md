# 가위바위보 이미지 분류

손 모양 이미지가 가위, 바위, 보 중 어느 클래스인지 분류하는 CNN 프로젝트임. Google Colab과 TensorFlow/Keras로 데이터 입력, 모델 구성, 학습 곡선 시각화, 테스트셋 평가와 개별 이미지 예측 과정을 정리했음.

## 모델 구조

입력 이미지를 150 × 150 크기로 조정한 뒤 다음 구조로 분류함.

```text
이미지
  → 좌우 반전·회전·확대 데이터 증강
  → 픽셀값 정규화
  → Conv2D(32) → MaxPooling
  → Conv2D(64) → MaxPooling
  → Conv2D(128) → MaxPooling
  → Dense(128) → Dropout(0.4)
  → Softmax(가위·바위·보)
```

Adam optimizer와 sparse categorical cross-entropy를 사용했음. 기존 실행은 10 epoch로 학습했음. 데이터 폴더에서 읽은 클래스 순서를 예측 라벨에도 적용하도록 노트북을 수정했음.

## 데이터 구성

데이터셋은 저장소에 포함하지 않았음. 데이터 폴더를 Google Drive에 준비한 뒤 노트북의 `DATA_DIR`을 실제 경로로 지정해야 함.

```text
Rock-Paper-Scissors/
├── train/
│   ├── paper/
│   ├── rock/
│   └── scissors/
└── test/
    ├── paper/
    ├── rock/
    └── scissors/
```

학습 폴더의 20%를 검증용으로 분리함. 별도 test 폴더는 학습과 검증을 마친 뒤 최종 평가에 사용함.

## 실행 방법

1. [노트북](notebooks/rock_paper_scissors_cnn.ipynb)을 Google Colab에서 엶.
2. Google Drive를 연결하고 데이터 폴더 경로를 확인함.
3. 셀을 순서대로 실행함.
4. 마지막 평가 셀에서 테스트 정확도와 혼동 행렬을 확인함.

기존 노트북 실행 기록에는 train 2,016장, validation 504장, test 372장이 기록돼 있음. 기존 코드의 평가 셀은 test 데이터가 아니라 validation 데이터를 평가했고, 저장된 정확도 0.998도 validation 점수였음. 따라서 해당 수치는 test 성능이 아님. 공개용 노트북에서는 평가 대상을 test 데이터로 수정했음. 수정본의 test 점수는 아직 새로 실행해 확인하지 않았음.

## 한계 및 후속 과제

- 배경, 조명, 손 방향이 달라지는 실제 환경에서의 성능은 검증하지 않았음.
- 높은 검증 점수만으로 새로운 사람이나 카메라에 대한 일반화를 주장할 수 없음.
- 별도 test 결과를 기록하고 클래스별 정밀도·재현율과 혼동 행렬을 함께 확인해야 함.
- 직접 촬영한 이미지를 추가 평가에 사용할 때 본인과 타인의 사진을 공개 저장소에 포함하지 않아야 함.

## 파일 구성

```text
projects/rock-paper-scissors/
├── README.md
├── requirements.txt
└── notebooks/
    └── rock_paper_scissors_cnn.ipynb
```
