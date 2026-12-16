# PaMoon

> Galaxy Watch에서 수집한 ECG를 딥러닝 임베딩으로 변환하고 등록 신호와 비교하는 Wear OS·Web·AI 통합 인증 프로토타입

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Java-007396?style=flat-square&logo=openjdk&logoColor=white" alt="Java">
  <img src="https://img.shields.io/badge/Wear_OS-4285F4?style=flat-square&logo=wearos&logoColor=white" alt="Wear OS">
</p>

> 이 저장소는 5인 팀 설계 프로젝트를 포트폴리오 목적으로 재구성한 버전입니다.<br>
> 생체인식 연구용 프로토타입이며 의료 진단, 치료, 건강 상태 판정 또는 상용 인증을 목적으로 하지 않습니다.

- 진행 기간: 2026.03–2026.06
- 참여 인원: 5명

## 문제와 목적

지문과 얼굴 같은 외부 노출형 생체정보는 촬영이나 복제의 대상이 될 수 있고, 유출된 뒤 새 정보로 교체하기 어렵습니다. 이 프로젝트는 신체 내부에서 연속적으로 발생하는 ECG의 개인별 파형 특징을 기존 인증 수단을 보완하는 입력으로 활용하고, 다음 과정을 하나의 시스템 흐름으로 연결하는 것을 목표로 했습니다.

1. Galaxy Watch에서 단일 유도(Lead I) ECG를 측정합니다.
2. 측정값과 품질 메타데이터를 JSON으로 만들어 Flask 서버로 전송합니다.
3. 신호를 정제하고 R-peak를 기준으로 심박 구간을 분할합니다.
4. Plain CNN1D가 각 구간을 256차원 임베딩으로 변환합니다.
5. 등록 임베딩과 측정 임베딩의 cosine similarity를 계산해 인증 결과를 생성합니다.
6. ECG 파형, 신호 품질과 인증 기록을 Web 화면에서 확인합니다.

ECG 유사도는 이 프로젝트가 정의한 데이터와 조건에서 계산한 생체인식 값입니다. 사람의 건강 상태나 임상적 이상 여부를 판단하지 않습니다.

## 시스템 구조

Wear OS 앱이 Samsung Health Sensor SDK로 ECG를 수집해 Flask API에 전달합니다. Backend는 신호 품질을 확인한 뒤 R-peak 중심 구간별 임베딩을 생성하고, 등록 템플릿과의 유사도를 계산합니다. 사용자와 인증 기록은 SQLite에 저장하며 Web Client는 파형, 품질 지표와 결과를 표시합니다.

<table align="center">
  <thead>
    <tr>
      <th>구성 요소</th>
      <th>실제 역할</th>
      <th>코드 근거</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Wear OS 앱</td>
      <td>30초 ECG 측정, 유효 샘플 선별, JSON 저장과 서버 전송</td>
      <td><a href="ECGMonitor/">ECGMonitor/</a>, <a href="ECGMonitor/app/src/main/java/com/samsung/android/ecgmonitor/MainActivity.java">MainActivity.java</a></td>
    </tr>
    <tr>
      <td>학습·평가</td>
      <td>전처리, record 단위 분할, 네 가지 모델 학습과 및 평가</td>
      <td><a href="src/">src/</a>, <a href="src/pipeline.py">pipeline.py</a></td>
    </tr>
    <tr>
      <td>Flask API</td>
      <td>사용자 설정, ECG 등록·인증, 최근 결과와 인증 기록 API 제공</td>
      <td><a href="ECG_Auth/app.py">ECG_Auth/app.py</a></td>
    </tr>
    <tr>
      <td>추론 서비스</td>
      <td>R-peak 중심 분할, 임베딩 추출, 심박 유사도 계산과 판정</td>
      <td><a href="ECG_Auth/services/inference_service.py">inference_service.py</a></td>
    </tr>
    <tr>
      <td>SQLite</td>
      <td>사용자, 템플릿 경로와 인증 기록 저장</td>
      <td><a href="ECG_Auth/services/db_service.py">db_service.py</a></td>
    </tr>
    <tr>
      <td>Web Client</td>
      <td>ECG 파형, 품질·HRV 지표, 인증 결과와 PDF 리포트 표시</td>
      <td><a href="ECG_Auth/templates/">templates/</a>, <a href="ECG_Auth/static/">static/</a></td>
    </tr>
  </tbody>
</table>

## 핵심 기능과 확인 가능한 결과

### ECG 수집과 신호 품질 확인

- Wear OS 앱은 `ECG_ON_DEMAND` 트래커에서 500 Hz ECG를 30초 동안 수집합니다.
- 전극 접촉 상태, 유효·무효 샘플 수와 측정 완성도를 JSON에 함께 기록합니다.
- Backend는 등록과 인증에 서로 다른 품질 기준을 적용하며 기준 미달 신호의 처리를 중단합니다.
- 심박수, RR 간격 안정성, SDNN과 RMSSD를 분석 결과에 포함하지만 의료적 해석에는 사용하지 않습니다.

### 임베딩 기반 등록과 인증

- 학습 입력은 ECG-ID Lead I 신호의 RR 구간을 400 sample로 리샘플해 구성합니다.
- ResNet1D, Plain CNN1D, BiLSTM과 CNN-BiLSTM을 동일 파이프라인에서 학습·평가할 수 있습니다.
- 학습 기록과 테스트 기록이 겹치지 않도록 사람별 기록을 train·validation·test로 나누는 record 단위 분할을 구현했습니다.
- 운영 흐름은 여러 심박 구간에서 256차원 임베딩을 만들고, 등록·측정 임베딩 행렬의 cosine similarity를 집계합니다.

`ECG_Auth/models/plain_cnn1d_config.json`의 기본 임계값 `0.85`는 초기 휴리스틱입니다. 실제 배포 임계값으로 해석하려면 [`calibrate_threshold.py`](ECG_Auth/scripts/calibrate_threshold.py)로 별도 측정 데이터의 FAR·FRR을 확인하고 다시 보정해야 합니다.

### 학회 발표와 내부 평가

학회 발표 논문과 최종 발표 자료는 ECG-ID Database 90명, 약 310개 기록에서 추출한 약 7,430개 심박 구간을 사용한 결과를 다음과 같이 기록합니다.

<table align="center">
  <thead>
    <tr>
      <th align="center">모델</th>
      <th align="center">Classification</th>
      <th align="center">1-Beat ID</th>
      <th align="center">2-Beat ID</th>
      <th align="center">3-Beat ID</th>
      <th align="center">AUC</th>
      <th align="center">EER</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">ResNet1D</td>
      <td align="center"><strong>0.8240</strong></td>
      <td align="center">0.8216</td>
      <td align="center"><strong>0.8776</strong></td>
      <td align="center"><strong>0.9014</strong></td>
      <td align="center">0.9918</td>
      <td align="center">0.0426</td>
    </tr>
    <tr>
      <td align="center"><strong>Plain CNN1D</strong></td>
      <td align="center">0.8164</td>
      <td align="center"><strong>0.8427</strong></td>
      <td align="center"><strong>0.8776</strong></td>
      <td align="center">0.8951</td>
      <td align="center"><strong>0.9928</strong></td>
      <td align="center"><strong>0.0365</strong></td>
    </tr>
    <tr>
      <td align="center">BiLSTM</td>
      <td align="center">0.8015</td>
      <td align="center">0.8087</td>
      <td align="center">0.8551</td>
      <td align="center">0.8793</td>
      <td align="center">0.9849</td>
      <td align="center">0.0513</td>
    </tr>
    <tr>
      <td align="center">CNN-BiLSTM</td>
      <td align="center">0.8135</td>
      <td align="center">0.8187</td>
      <td align="center">0.8666</td>
      <td align="center">0.8861</td>
      <td align="center">0.9889</td>
      <td align="center">0.0451</td>
    </tr>
  </tbody>
</table>

- 학회 발표: 「ECG 심박 기반 개인 식별을 위한 딥러닝 모델 비교 연구」, 임종서(제1저자)·한주혁(교신저자), 대한전자공학회 2026 하계종합학술대회(2026.06, 포스터)

Plain CNN1D는 발표 결과에서 가장 높은 AUC와 가장 낮은 EER을 기록해 Web 인증 흐름의 임베딩 모델로 선정됐습니다. 저장소에는 위 수치의 원본 결과 CSV, 학습 로그와 모델 가중치가 없어 현재 공개 파일만으로 수치를 독립 재현할 수는 없습니다.

이 평가는 동일한 등록 인물의 다른 기록을 나누어 비교하는 closed-set, record 단위 조건입니다. 미등록 사용자 판별, 다른 장치·시점·활동 상태와 일반 사용자 집단의 성능을 입증하지 않습니다.

### Galaxy Watch 실측

2026년 6월 Galaxy Watch 6로 17명이 각자 30초 ECG를 두 번 측정해 첫 측정은 등록에, 두 번째 측정은 인증에 사용했습니다. 최종 발표 자료에 기록된 결과는 다음과 같습니다.

<table align="center">
  <thead>
    <tr><th align="center">인증 측정의 신호 품질</th><th align="center">인원</th><th align="center">성공</th><th align="center">실패</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">높음</td><td align="center">7</td><td align="center">7</td><td align="center">0</td></tr>
    <tr><td align="center">중간</td><td align="center">6</td><td align="center">5</td><td align="center">1</td></tr>
    <tr><td align="center">낮음</td><td align="center">2</td><td align="center">1</td><td align="center">1</td></tr>
    <tr><td align="center">확인 필요</td><td align="center">2</td><td align="center">0</td><td align="center">2</td></tr>
    <tr><td align="center"><strong>전체</strong></td><td align="center"><strong>17</strong></td><td align="center"><strong>13 (76.5%)</strong></td><td align="center"><strong>4</strong></td></tr>
  </tbody>
</table>

측정 데이터는 생체정보이므로 공개하지 않습니다. 17명을 한 번 측정한 내부 결과이며, 일반 사용자 집단이나 다른 장치·측정 환경의 성능으로 해석할 수 없습니다.

### Web 표시와 기록

- Watch 자동 전송과 ECG JSON 수동 업로드
- 등록 파형과 현재 파형 비교, cosine similarity와 인증 결과 표시
- 사용자별 템플릿 및 인증 기록 저장
- 신호 품질, 심박수, RR 안정성과 HRV 보조 지표 표시
- 브라우저에서 인증 결과 PDF 생성

### 실제 구현 화면

아래 화면은 비식별 테스트 데이터로 확인한 Web 대시보드와 Wear OS 측정 흐름입니다.

<table align="center">
  <thead>
    <tr>
      <th align="center" width="70%">웹 대시보드</th>
      <th align="center" width="30%">웨어러블 측정 화면</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="top">
        <img src="docs/images/web-dashboard.png" alt="비식별 테스트 데이터로 표시한 ECG 웹 인증 대시보드" width="88%">
      </td>
      <td align="center" valign="top">
        <img src="docs/images/wearable-start.png" alt="웨어러블 ECG 수집 시작 화면" width="78%"><br><br>
        <img src="docs/images/wearable-measuring.png" alt="웨어러블 ECG 수집 중 화면" width="78%">
      </td>
    </tr>
  </tbody>
</table>

## 내가 담당한 역할

### 임종서 · ENG2

최종 발표 자료의 ENG2 역할 기록, ENG2 작성 설계 문서와 현재 공개 저장소의 코드·Git 이력을 기준으로 다음 범위를 정리했습니다.

- ECG-ID 로드, 필터링, R-peak 검출과 심박 분할 파이프라인 구성
- ResNet1D, Plain CNN1D, BiLSTM과 CNN-BiLSTM 학습·평가 코드 구성
- 256차원 임베딩 추출, cosine similarity 비교와 임계값 보정 도구 구현
- Samsung Health Sensor SDK 기반 Galaxy Watch ECG 수집·전송 앱 구성
- Flask API, SQLite, 신호 품질·HRV 분석과 인증 기록 처리 구현
- Web 대시보드와 전체 수집·등록·인증 흐름 연결
- 기본설계서, 상세설계서, 사용자 매뉴얼과 소스코드 분석표 작성

최종 발표와 설계 산출물은 5인 팀의 공동 결과입니다. 위 목록은 팀 전체 결과를 개인 성과로 간주하지 않고, 현재 공개 저장소에서 확인되는 ENG2의 구현 범위를 구분한 것입니다.

## 실행·재현 방법

### 사전 조건

- Python 환경
- Android Studio, Android SDK 36과 Wear OS 지원 Galaxy Watch
- Samsung Health Sensor SDK의 AAR 파일
- PhysioNet에서 별도로 받은 ECG-ID Database v1.0.0
- Web 인증을 실행할 경우 학습·내보내기를 마친 embedding 모델

저장소는 Python 버전을 고정하지 않으며 Samsung SDK, ECG-ID 원본과 모델 가중치를 포함하지 않습니다.

### 1. Python 패키지 설치

가상환경을 활성화한 뒤 학습 파이프라인과 Web 서버 의존성을 설치합니다.

```bash
pip install -r requirements.txt
pip install -r ECG_Auth/requirements.txt
```

### 2. 학습 데이터 경로 설정

ECG-ID Database를 공식 배포처에서 내려받아 로컬에서 압축을 풉니다. [`src/config.py`](src/config.py)의 `PROJECT_ROOT`, `EXTRACT_DIR`, `DATASET_DIR`와 출력 경로는 현재 Google Colab 기준이므로 실행 환경에 맞게 수정해야 합니다.

학습·평가 진입점은 [`run_full_experiment`](src/pipeline.py)이며 `resnet1d`, `plain_cnn1d`, `bilstm`, `cnn_bilstm` 중 하나를 선택할 수 있습니다. 데이터 크기와 TensorFlow 환경에 따라 학습 시간이 달라집니다.

### 3. Flask 인증 서버 실행

Web 인증은 `ECG_Auth/models/plain_cnn1d_embedding.keras`를 요구합니다. 공개 저장소에는 이 파일과 이를 자동으로 내보내는 명령이 포함되어 있지 않으므로, 학습한 모델의 `embedding_l2norm` 출력을 별도 Keras 모델로 저장한 뒤 배치해야 합니다.

Secret Key를 환경변수로 설정하고 서버를 실행합니다.

```powershell
$env:ECG_AUTH_SECRET_KEY="replace-with-a-random-secret"
python ECG_Auth/app.py
```

```bash
export ECG_AUTH_SECRET_KEY="replace-with-a-random-secret"
python ECG_Auth/app.py
```

브라우저에서 `http://127.0.0.1:5000`으로 접속합니다. 임계값과 품질 정책은 [`plain_cnn1d_config.json`](ECG_Auth/models/plain_cnn1d_config.json), 정책 설명은 [`auth_policy.md`](ECG_Auth/docs/auth_policy.md)에서 확인할 수 있습니다.

### 4. Galaxy Watch 앱 실행

1. [Samsung Health Sensor SDK](https://developer.samsung.com/health/sensor/guide/introduction.html)를 이용 조건에 따라 내려받습니다.
2. SDK의 AAR 파일을 `ECGMonitor/app/libs/`에 둡니다.
3. `MainActivity.java`의 `YOUR_SERVER_IP`를 Flask 서버 주소로 변경합니다.
4. Android Studio에서 `ECGMonitor`를 열고 지원되는 Galaxy Watch 실기기에서 실행합니다.

ECG 측정은 Samsung Health Platform과 ECG를 지원하는 실기기가 필요합니다. 정적 검사나 에뮬레이터만으로 측정 성공을 확인할 수 없습니다.

## 제한 사항과 출처

### 재현 및 해석의 제한

- 발표 성능표의 원본 결과 파일, 실행 로그와 모델 가중치가 공개되어 있지 않아 수치를 독립적으로 재현할 수 없습니다.
- record 단위 분할은 동일 기록의 심박이 여러 분할에 섞이는 것을 막지만, 동일 인물의 서로 다른 기록은 학습과 테스트에 포함될 수 있습니다.
- 학습은 RR 구간, Web 인증 서버는 R-peak 중심 0.8초 구간을 입력으로 사용해 두 입력 구성이 다릅니다.
- 기본 인증 임계값 `0.85`는 초기 휴리스틱이며 사용자 집단, 장치와 측정 환경별 보정을 마친 값이 아닙니다.
- 공개 코드에는 자동화된 테스트가 없으며, Galaxy Watch 실측 원본 데이터와 인증 결과 기록은 공개하지 않습니다.
- Web 서버는 개발용 Flask 실행 방식이며 전송 구간 암호화, 운영 배포, 접근 제어와 보안 감사를 제공하지 않습니다.
- 저장된 ECG, 사용자 정보, 임베딩과 인증 기록은 민감한 생체정보로 취급해야 합니다.
- 이 저장소에는 자체 `LICENSE` 파일이 없어 프로젝트 코드의 재사용·배포 조건이 별도로 선언되어 있지 않습니다.

### 데이터와 SDK 이용 조건

- ECG 원본, 개인 측정값, 등록 템플릿, SQLite DB와 인증 로그를 저장소에 포함하지 않습니다.
- [ECG-ID Database v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/)은 PhysioNet의 데이터 이용 조건과 인용 지침을 따라 별도로 받아야 합니다.
- Samsung Health Sensor SDK와 AAR 파일은 [Samsung Developer 안내](https://developer.samsung.com/health/sensor/guide/introduction.html)와 해당 이용 조건을 따라야 하며 이 저장소에서 재배포하지 않습니다.
- Watch 앱은 Samsung의 ECG Monitor Sample 구조를 바탕으로 확장했으며 소스 머리말의 Apache License 2.0 고지를 유지합니다.
- Web 화면에 포함된 카페24 심플해 글꼴의 고지는 [`FONT_LICENSE.md`](ECG_Auth/FONT_LICENSE.md)에서 확인할 수 있습니다.

### 프로젝트 및 외부 자료

- ECG-ID Database: [PhysioNet ECG-ID Database v1.0.0](https://physionet.org/content/ecgiddb/1.0.0/)
- Samsung Health Sensor SDK: [공식 개요](https://developer.samsung.com/health/sensor/guide/introduction.html)
- Samsung ECG Monitor Sample: [공식 샘플](https://developer.samsung.com/health/sensor/sample/ecg-monitor.html)

---

© 2026 PaMoon 프로젝트 참여자. All rights reserved. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
