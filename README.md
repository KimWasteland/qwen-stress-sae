# Qwen2.5-3B 안의 스트레스 표현 찾기

언어 모델이 "이 글을 쓴 사람은 스트레스를 받고 있다"는 것을 안다면, 그 정보는 모델 안에서 어떤 모양으로 들어 있을까? 이 저장소는 Qwen2.5-3B-Instruct의 내부 값을 probe와 sparse autoencoder(SAE)로 들여다보며 이 질문에 답한 실험 코드와 결과다.

데이터는 Reddit 글에 스트레스 여부를 붙인 Dreaddit(Turcan & McKeown, 2019)을 썼다.


## 한 줄 요약

모델 안에 "스트레스" 노드 하나가 있는 것이 아니라, 감정적 동요, 자기 부족감, 하기 어려움, 몸의 피로 같은 요소들이 서로 다른 노드로 나뉘어 있고, 그 노드를 키우면 모델이 쓰는 글도 그 방향으로 바뀐다.


## 연구 질문

| | 질문 | 결과 |
|---|---|---|
| RQ1 | 모델 내부 값으로 스트레스 글과 아닌 글을 구분할 수 있는가? | 22~23층에서 AUC 0.88. 단어 기반 분류기(0.84), 커뮤니티 정보(0.61)보다 높다. |
| RQ2 | SAE 노드 중 스트레스 글을 구분하는 노드가 있는가? | 교차검증 5번 모두에서 뽑힌 노드 9개, 9개 모두 테스트 데이터에서 유의 |
| RQ3 | 그 노드들은 스트레스를 통째로 나타내는가, 요소를 나누어 맡는가? | 요소를 나누어 맡는다 (아래 표) |
| RQ4 | 노드를 키우면 모델이 쓰는 글이 바뀌는가? | 노드의 뜻대로 바뀐다 |


## 실험 절차

| 단계 | 하는 일 | 코드 |
|---|---|---|
| 0 | Dreaddit 3,526개 정리 (스트레스 1,848, 아님 1,678) | data/build_dreaddit_dataset.py |
| 1 | 층마다 로지스틱 회귀 probe를 붙여 어느 층에 스트레스 정보가 많은지 찾기 | stage1/ |
| 2 | 고른 층(22층)에 TopK SAE 학습 (FineWeb 영어 문서 5천만 토큰, 노드 16,384개) | stage2/ |
| 3 | 학습 데이터에서 스트레스 글을 잘 구분하는 후보 노드 찾기 | stage3/ |
| 4 | 테스트 데이터로 후보 노드 검증, 일반 문서에서 노드가 켜지는 곳 읽기 | stage4/ |
| 5 | 노드 방향을 hidden state에 더해 모델이 쓰는 글이 어떻게 바뀌는지 보기 | stage5/ |

모든 판정은 학습에 쓰지 않은 데이터로 했다. 1단계는 중첩 교차검증(바깥 5묶음, 안쪽 4묶음), 3단계와 4단계는 같은 5묶음 교차검증을 썼다. 유의성은 부트스트랩 2,000회로 구했다.


## 주요 결과

### 1단계: 층별 probe

![층별 AUC](outputs/stage1/inner_cv_auc_by_layer.png)

| 분류기 | 테스트 AUC |
|---|---:|
| Qwen 내부 값 (mean 요약, 22~25층) | **0.882** |
| TF-IDF 단어 | 0.840 |
| 0번층 (임베딩) | 0.809 |
| 커뮤니티 정보만 | 0.610 |
| 글 길이만 | 0.535 |

모든 비교에서 p < .001이다.

### 2단계: SAE 품질

| 평가 데이터 | 설명 못 한 분산 (FVU) | 손실 회복률 |
|---|---:|---:|
| FineWeb 평가 문서 | 0.183 | 0.984 |
| Dreaddit 글 | 0.220 | 0.992 |

SAE로 22층 값을 바꿔 끼워도 모델의 다음 토큰 예측 성능이 거의 그대로 유지된다.

### 3, 4단계: 스트레스 노드

| 노드 | 테스트 AUC | 켜지는 곳 |
|---|---:|---|
| 5089 | 0.781 | 감정적 동요 (불안, 슬픔, 버거움) |
| 13395 | 0.708 | 물건이나 서비스에 대한 불만 |
| 15507 | 0.703 | 분명하게 읽히지 않음 |
| 7449 | 0.690 | 어려움을 서술한 문장의 끝 |
| 14104 | 0.690 | 나쁜 결과, 대가 |
| 15322 | 0.690 | 자기 부족감, 소외감 |
| 10943 | 0.675 | 무언가 하기 어려움 |
| 7609 | 0.674 | 몸의 피로, 통증 |
| 10753 | 0.674 | 도움을 구하는 글의 첫 문장 |

9개 모두 Bonferroni 보정 기준(0.05 / 9)에서 유의하다. 가장 강한 5089번은 10개 커뮤니티 모두에서 AUC 0.72 이상이라, 특정 주제에 반응하는 노드가 아니다.

### 5단계: 노드 증폭

프롬프트 "My schedule this week is"에 이어 쓰게 했을 때:

| 조건 | 모델이 이어 쓴 글 |
|---|---|
| 그대로 | as follows: Monday: 8 AM to 12 PM, Math class ... |
| 5089번 키움 | a mix of anxiety and depression. I feel like it's hard to get out of bed ... |
| 15322번 키움 | that I am not a part of the group. ... Am I inadequate ... |
| 7609번 키움 | I'm not sure if it's because of the cold or from lack of energy. ... feel very weak |

전체 예시는 outputs/stage5/steer_examples.txt에 있다.


## 실행 방법

GPU 메모리 12GB에서 돌렸다.

```bash
pip install -r requirements.txt

python data/build_dreaddit_dataset.py
python stage1/extract_hidden_states.py
python stage1/run_probes.py
python stage2/build_corpus.py
python stage2/train_sae.py
python stage2/evaluate_sae.py
python stage3/find_candidate_nodes.py
python stage4/validate_nodes.py
python stage5/steer_examples.py
```

설정값은 모두 configs/ 아래 yaml 파일에 있다. 난수 시드는 모든 단계에서 0이다.

용량이 큰 파일(FineWeb 코퍼스, hidden state, SAE 가중치, 글별 노드 값)은 저장소에 넣지 않았다. 위 스크립트를 차례로 돌리면 다시 만들어진다.


## 폴더 구성

| 경로 | 내용 |
|---|---|
| configs/ | 단계별 설정 |
| data/ | Dreaddit 전처리 스크립트 |
| stage1/ ~ stage5/ | 단계별 코드 |
| outputs/ | 단계별 결과 표와 그림 |
| research_process.md | 데이터, 방법, 수식, 결과, 한계까지 정리한 상세 문서 |


## 더 자세한 내용

방법의 세부 설정, 부트스트랩 수식, 노드별 문맥 예시, 한계와 남은 분석은 [research_process.md](research_process.md)에 정리했다.


## 참고문헌

Gao, L., la Tour, T. D., Tillman, H., Goh, G., Troll, R., Radford, A., Sutskever, I., Leike, J., & Wu, J. (2024). Scaling and evaluating sparse autoencoders. arXiv:2406.04093.

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557.

Qwen Team. (2024). Qwen2.5 technical report. arXiv:2412.15115.

Turcan, E., & McKeown, K. (2019). Dreaddit: A Reddit dataset for stress analysis in social media. Proceedings of the Tenth International Workshop on Health Text Mining and Information Analysis (LOUHI 2019).
