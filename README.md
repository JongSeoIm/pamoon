# ECG 기반 개인식별 및 인증 시스템

Galaxy Watch에서 측정한 ECG(Electrocardiogram, 심전도)를 딥러닝 임베딩으로 변환하고, 등록 템플릿과의 유사도를 비교해 사용자를 식별·인증하는 Web·AI 통합 프로토타입입니다.

> 본 프로젝트는 생체인식 연구 및 시스템 구현을 위한 프로토타입이며, 의료 진단이나 치료 목적으로 사용할 수 없습니다.

| 구분 | 내용 |
| --- | --- |
| 진행 기간 | 2026.03–2026.06 |
| 프로젝트 형태 | 융합캡스톤디자인 · 개인 개발 |
| 개발자 | 임종서 |
| 핵심 기술 | Python, TensorFlow, Flask, SQLite, Java, JavaScript |
| 입력 장치 | Samsung Galaxy Watch · Lead I ECG |

## 프로젝트 소개

지문과 얼굴은 편리한 생체정보지만 외부에 노출되기 쉽고, 유출 이후 변경하기 어렵다는 한계가 있습니다. 이 프로젝트는 사람마다 다른 ECG 파형 특성을 **심장 지문**으로 활용하여 기존 인증 수단을 보완하는 것을 목표로 했습니다.

ECG 신호의 품질을 확인하고 R-peak를 기준으로 심박을 분할한 뒤, Plain CNN1D에서 256차원 임베딩을 생성합니다. 등록된 템플릿과 현재 ECG의 cosine similarity를 비교해 인증 여부를 판단하며, 전체 과정은 Galaxy Watch 앱·Flask 서버·웹 대시보드로 연결됩니다.

### 주요 기능

- Galaxy Watch 기반 Lead I ECG 측정 및 JSON 전송
- 필터링, R-peak 검출, beat segmentation을 포함한 ECG 전처리
- Plain CNN1D 기반 256차원 ECG 임베딩 생성
- Cosine similarity와 threshold 기반 사용자 등록·인증
- 신호 품질, 심박수, RR 안정성 및 HRV 지표 분석
- ECG 파형·유사도·인증 결과 웹 시각화
- 사용자·인증 기록 SQLite 저장 및 PDF 리포트 생성

## 시연 화면

### 웹 인증 대시보드

<p align="center">
  <img src="docs/images/dashboard-demo.png" alt="ECG 웹 인증 대시보드 시연 화면" width="100%">
</p>

### Galaxy Watch ECG Collector

<p align="center">
  <img src="docs/images/watch-collector.png" alt="Galaxy Watch ECG Collector 시연 화면" width="360">
</p>

## 시스템 아키텍처

<p align="center">
  <img src="docs/architecture.svg" alt="ECG 개인식별 시스템 아키텍처 및 인증 파이프라인" width="100%">
</p>

1. Galaxy Watch에서 500Hz Lead I ECG를 측정하고 JSON으로 변환합니다.
2. Flask API가 ECG 데이터와 사용자 요청을 수신합니다.
3. 신호 품질 검사와 R-peak 기반 심박 분할을 수행합니다.
4. Plain CNN1D가 각 심박을 256차원 임베딩으로 변환합니다.
5. 등록 템플릿과 현재 ECG의 cosine similarity를 비교합니다.
6. 인증 결과와 품질 정보를 SQLite와 웹 대시보드에 반영합니다.

## 데이터셋

모델 개발에는 [PhysioNet ECG-ID Database v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/)을 사용했습니다.

| 항목 | 내용 |
| --- | --- |
| 피험자 수 | 90명 |
| ECG 기록 수 | 310개 |
| 유도 방식 | Lead I |
| 샘플링 주파수 | 500Hz |
| 기록 길이 | 기록당 20초 |
| 심박 샘플 | 약 7,430개 |
| 모델 입력 길이 | 심박당 400 samples |

데이터 분할은 동일 인물의 기록이 학습·검증·테스트 세트에 중복되지 않도록 **record-aware split**을 적용했습니다. ECG 원본 데이터와 개인 측정 데이터는 저장소에 포함하지 않으며, 공식 배포처에서 라이선스 조건에 따라 별도로 내려받아야 합니다.

## 모델 비교 및 선정

동일한 전처리·분할 조건에서 ResNet1D, Plain CNN1D, BiLSTM, CNN-BiLSTM을 비교했습니다.

| 모델 | Classification | 1-Beat ID | 2-Beat ID | 3-Beat ID | AUC | EER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet1D | **0.8240** | 0.8216 | **0.8776** | **0.9014** | 0.9918 | 0.0426 |
| **Plain CNN1D** | 0.8164 | **0.8427** | **0.8776** | 0.8951 | **0.9928** | **0.0365** |
| BiLSTM | 0.8015 | 0.8087 | 0.8551 | 0.8730 | 0.9849 | 0.0513 |
| CNN-BiLSTM | 0.8135 | 0.8187 | 0.8666 | 0.8861 | 0.9889 | 0.0451 |

Plain CNN1D는 가장 높은 AUC, 가장 낮은 EER, 가장 높은 1-Beat 식별 정확도를 보였고 구조가 단순해 실시간 인증 파이프라인에 적용하기 적합했습니다.

> 위 결과는 ECG-ID Database를 사용한 프로젝트 내부 평가 결과입니다. 범용 생체인식 성능이나 의료적 유효성을 의미하지 않습니다.

## 담당 범위

프로젝트의 소프트웨어 설계와 구현 전반을 담당했습니다.

- ECG-ID 데이터 로드, 필터링 및 정규화
- R-peak 검출과 beat segmentation
- 학습 데이터셋 구성 및 record-aware split
- ResNet1D, Plain CNN1D, BiLSTM, CNN-BiLSTM 비교 실험
- ECG 임베딩 추출 및 cosine similarity 인증 로직
- 인증 threshold 보정과 신호 품질 정책
- Samsung Health Sensor SDK 기반 Galaxy Watch 앱
- Flask API, SQLite, 인증 기록 및 PDF 리포트
- 웹 대시보드와 전체 시스템 연동

## 기술 스택

| 영역 | 기술 |
| --- | --- |
| AI·신호 처리 | Python, TensorFlow, PyTorch, NumPy, SciPy, WFDB, NeuroKit2 |
| Backend | Flask, SQLite, Werkzeug |
| Web | HTML, CSS, JavaScript, Plotly.js, jsPDF |
| Wearable | Java, Wear OS, Samsung Health Sensor SDK |
| 개발 환경 | Android Studio, Google Colab, Git, GitHub |

## 프로젝트 구조

```text
26_Capstone/
├── src/                    # ECG 전처리·학습·평가 파이프라인
├── ECGMonitor/             # Galaxy Watch ECG 측정 앱
├── ECG_Auth/
│   ├── app.py              # Flask 웹 서버
│   ├── services/           # DB·추론·신호 품질·PDF 서비스
│   ├── scripts/            # 임계값 보정 및 실행 점검
│   ├── models/             # 공개 가능한 모델 설정
│   ├── templates/          # 웹 대시보드 HTML
│   └── static/             # CSS·JavaScript·글꼴
├── docs/                   # 아키텍처 및 시연 이미지
├── requirements.txt
└── README.md
```

## 실행 방법

### 1. AI 파이프라인 환경 구성

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

ECG-ID 원본은 저장소의 `data/`가 아닌 별도 로컬 경로에 내려받고 `src/config.py`에서 경로를 설정합니다.

### 2. Flask 인증 서버 실행

```bash
pip install -r ECG_Auth/requirements.txt
```

Secret Key를 환경변수로 설정한 뒤 서버를 실행합니다.

```powershell
$env:ECG_AUTH_SECRET_KEY="replace-with-a-random-secret"
python ECG_Auth/app.py
```

```bash
export ECG_AUTH_SECRET_KEY="replace-with-a-random-secret"
python ECG_Auth/app.py
```

학습된 embedding 모델은 공개 저장소에 포함하지 않습니다. 실행 전 모델 파일을 `ECG_Auth/models/plain_cnn1d_embedding.keras`에 배치해야 합니다.

### 3. Galaxy Watch 앱 실행

1. [Samsung Health Sensor SDK](https://developer.samsung.com/health/sensor/guide/introduction.html)를 내려받습니다.
2. SDK의 AAR 파일을 `ECGMonitor/app/libs/`에 배치합니다.
3. `MainActivity.java`의 `YOUR_SERVER_IP`를 Flask 서버 주소로 변경합니다.
4. Android Studio에서 프로젝트를 열고 Galaxy Watch 실기기에서 실행합니다.

Samsung Health Sensor SDK의 ECG 측정은 지원되는 Galaxy Watch 실기기와 Health Platform 환경이 필요합니다.

## 공개 저장소 정책

다음 항목은 개인정보 보호, 라이선스 및 저장소 용량을 고려해 제외했습니다.

- ECG 원본 데이터와 개인 측정 데이터
- 이름·생년월일 등 개인식별정보
- SQLite DB와 인증 기록
- `.env` 및 Secret Key
- 학습된 모델 가중치
- 빌드 결과물, 가상환경 및 로컬 설정

## 참고 자료

- [PhysioNet ECG-ID Database v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/)
- [Samsung Health Sensor SDK](https://developer.samsung.com/health/sensor/guide/introduction.html)
- [Samsung ECG Monitor Sample](https://developer.samsung.com/health/sensor/sample/ecg-monitor.html)
- [인증 정책](ECG_Auth/docs/auth_policy.md)
- [카페24 심플해 글꼴 라이선스](ECG_Auth/FONT_LICENSE.md)
