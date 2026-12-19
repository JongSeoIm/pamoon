# 논문 요약

**ECG 심박 기반 개인 식별을 위한 딥러닝 모델 비교 연구**<br>
Comparison of Deep Learning Models for ECG-based Biometric Identification Using Heartbeat Segments

- 저자: 임종서(제1저자), 한주혁(교신저자), 건양대학교 의료IT공학과
- 발표: 대한전자공학회 2026 하계종합학술대회, 2026.06, 포스터
- 키워드: ECG, Heartbeat, Segmentation, Biometric Identification

## 연구 목적

ECG는 사람마다 고유하고 위조하기 어려워 생체 인증 수단으로 쓸 수 있습니다. 이 연구는 같은 심박 구간 입력에서 합성곱 기반 모델과 순환 신경망 기반 모델 중 어느 쪽이 개인 식별과 본인 확인에 더 적합한지 비교합니다.

## 방법

**데이터**

- PhysioNet ECG-ID Database: 90명, 약 310개 기록, 500 Hz 단일 리드
- 전처리 후 약 7,000개 심박 샘플
- 같은 사람의 서로 다른 기록이 학습과 시험에 함께 들어가지 않도록 기록 단위로 분할

**전처리**

- 대역 통과 필터로 기저선 변동과 고주파 잡음 제거
- R-peak 검출 후 인접한 R-peak 사이의 RR 구간을 하나의 심박으로 분할
- 길이 400으로 리샘플링, Z-score 정규화, RR 길이 기준으로 비정상 구간 제외

**모델**

- Plain CNN1D: 합성곱과 풀링, 전역 풀링 뒤 완전 연결층
- ResNet1D: 잔차 연결을 더한 합성곱 모델
- BiLSTM: 얕은 합성곱 앞단 뒤에 양방향 LSTM
- CNN-BiLSTM: 합성곱과 양방향 LSTM을 결합한 모델
- 네 모델 모두 같은 입력을 256차원 임베딩(ECG 지문)으로 변환하고, L2 정규화한 임베딩을 코사인 유사도로 비교

**평가 지표**

- 분류: Top-1 정확도
- 식별: 심박 1개, 그리고 심박 2·3개의 임베딩을 평균한 정확도
- 본인 확인: ROC AUC, EER

## 결과

<table>
  <thead>
    <tr>
      <th align="center" width="200">모델</th>
      <th align="center" width="170">Classification</th>
      <th align="center" width="170">1-Beat ID</th>
      <th align="center" width="170">2-Beat ID</th>
      <th align="center" width="170">3-Beat ID</th>
      <th align="center" width="160">AUC</th>
      <th align="center" width="160">EER</th>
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
      <td align="center">Plain CNN1D</td>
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

- ResNet1D가 분류 정확도와 3-Beat 식별에서 가장 높았습니다.
- Plain CNN1D가 AUC가 가장 높고 EER이 가장 낮아 본인 확인 성능이 가장 좋았습니다.
- 임베딩을 t-SNE로 보면 ResNet1D와 Plain CNN1D의 사람별 군집이 더 뚜렷했습니다.
- 합성곱 기반 모델이 순환 신경망 기반 모델보다 전반적으로 성능이 높았습니다.

## 결론

가장 좋은 모델은 평가 목적에 따라 달랐습니다. 분류와 다중 심박 식별에는 ResNet1D, 본인 확인에는 Plain CNN1D가 적합했습니다. 이후 Fantasia 등 다른 데이터셋으로 교차 검증하고, open-set 본인 확인으로 확장할 계획입니다.

## PaMoon과의 관계

PaMoon의 Web 인증 흐름은 이 논문에서 본인 확인 성능(AUC·EER)이 가장 좋았던 Plain CNN1D를 임베딩 모델로 사용합니다.
