# fedvad: 제안 메소드 구현 (연합 약지도 비디오 이상 탐지, CLIP 기반)

`method_figure.png`의 구조를 그대로 옮긴 독립 PyTorch 구현입니다. VadCLIP 형식의 사전 추출 CLIP 특징(512차원, `.npy` [T,512])을 입력으로 받습니다.

## 파일
| 파일 | 내용 |
|---|---|
| `model.py` | Temporal module θ, Prompt generator P_G, 로컬 저랭크 프롬프트 ΔP_i=(α/r)A_iB_i, 고정 CLIP 텍스트 인코더(CoOp 방식), Context Separation |
| `losses.py` | Top-k MIL, λ(r)L_PEL, L_distill(KL, vacant class 포함), γL_prompt |
| `train.py` | 이벤트 클래스별 클라이언트 분할, 로컬 학습, FedNova 집계, AUC/AP 평가 |
| `data.py` | VadCLIP 리스트 csv / gt npy 로더, non-IID 분할 |
| `synth.py` | 스모크 테스트용 합성 특징 생성 |

## 그림 → 코드 대응과 설계 선택 (그림이 모호한 부분은 아래처럼 정함)
- **공유 파라미터 θ = Temporal module + P_G**: 서버에서 FedNova로 집계. 로컬 옵티마이저는 SGD(momentum 0.9)이고, FedNova의 정규화 계수 a_i는 momentum 보정식을 사용.
- **ΔP_i**: LoRA처럼 B=0으로 초기화, 클라이언트에만 남고 서버로 보내지 않음(Adam으로 학습).
- **P_G**: 공유 컨텍스트 토큰 + Temporal 출력 평균으로 조건화하는 meta-net(CoCoOp식 bias). `--cond none`이면 비조건 프롬프트.
- **ℓ_{t,c}**: h_t와 개인화 텍스트 특징 z_{i,c}의 코사인 유사도/τ. 이상 점수 s_t = 1 − softmax(ℓ_t)[Normal].
- **Top-k MIL**: k = max(1, T/16). 클래스별 top-k 평균 → CE(비디오 라벨) + 이상 점수 top-k 평균 → BCE.
- **Context Separation**: s_t(stopgrad)를 가중치로 h_t를 전경 f_fg / 배경 f_bg로 풀링.
- **L_PEL**: f_fg는 비디오 클래스의 고정 텍스트 u_c에, f_bg는 Normal 텍스트에 맞춤(CE). 텍스트 쪽 gradient 없음. λ(r)는 `--pel_warmup` 라운드 동안 선형 증가.
- **L_distill**: 교사 = 라운드 시작 시점의 전역 θ̄^r (ΔP=0), 학생 = 현재 로컬 θ_i의 "common prompt" 경로 (ΔP=0). 둘 다 고정 u_c로 fg/bg 클래스 점수 격자를 만들고, 모든 클래스(해당 클라이언트에 없는 vacant class 포함)에 대해 KL(q^T‖q^S), 온도 T=2.
- **L_prompt**: 클래스별 (1−cos(z_i, z_G)) + (1−cos(z_G, z_C)). 개인화 프롬프트가 전역 프롬프트에서 멀어지지 않게, 전역 프롬프트는 손으로 만든 "a video of {class}." 근처에 머물게 함.
- **총손실**: L_MIL + λ(r)L_PEL + β·L_distill + γ·L_prompt.
- **평가**: 프레임 단위 AUC/AP (스니펫 점수를 16프레임으로 반복). 전역 모델(ΔP=0)과, 각 클라이언트 ΔP_i를 붙인 개인화 모델의 평균을 둘 다 보고.

## 실행
```bash
pip install torch scikit-learn ftfy regex git+https://github.com/openai/CLIP.git

# 실제 UCF-Crime (VadCLIP 리스트/gt 사용, 경로가 다르면 --root_remap으로 치환)
python train.py \
  --train_list data/list/ucf_CLIP_rgb.csv \
  --test_list  data/list/ucf_CLIP_rgbtest.csv \
  --gt list/gt_ucf.npy \
  --root_remap /data/VadCLIP-data/UCFClipFeatures:/my/path/UCFClipFeatures \
  --text_encoder clip --num_clients 4 --rounds 30 --local_epochs 1 --out runs/ucf

# 스모크 테스트 (CLIP 가중치 없이, 합성 데이터)
python synth.py --out synth
python train.py --train_list synth/train.csv --test_list synth/test.csv --gt synth/gt_test.npy \
  --text_encoder surrogate --rounds 10 --out runs/smoke
```
결과는 `runs/<exp>/history.json`(라운드별 손실, AUC/AP, τ_i)와 `best.pt`에 저장됩니다.
