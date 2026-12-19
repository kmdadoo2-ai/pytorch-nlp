# PyTorch NLP Tutorial

위키독스 **딥 러닝 파이토치 교과서**의 자연어 처리 튜토리얼 저장소입니다. PyTorch와 Hugging Face Transformers를 중심으로 기초 머신러닝부터 언어 모델, RAG, LLM·VLM 파인튜닝까지 실습합니다.


## 예제 목록

현재 폴더의 25개 주제 폴더를 실제 예제 파일 기준으로 정리했습니다. 폴더 번호와 내부 파일 번호는 기존 이름을 유지했습니다.

| 폴더 | 주요 실습 내용 |
| --- | --- |
| [01. Introduction](<01. Introduction/>) | NLTK 데이터, pandas·NumPy·Matplotlib, 데이터 분리 |
| [02. Text Preprocessing](<02. Text Preprocessing/>) | 텐서 조작, 파이썬 클래스 |
| [03. Machine Learning](<03. Machine Learning/>) | 선형 회귀와 autograd, 다중 선형 회귀, nn.Module, 미니배치·DataLoader, 벡터·행렬 |
| [04. Logistic Regression](<04. Logistic Regression/>) | 로지스틱 회귀, nn.Module과 클래스 구현 |
| [05. Softmax Regression](<05. Softmax Regression/>) | 소프트맥스 회귀, MNIST 분류 |
| [06. Artificial Neural Network](<06. Artificial Neural Network/>) | 머신러닝 기초, 퍼셉트론, XOR, 손글씨·MNIST 분류, 과적합 |
| [07. RNN](<07. RNN/>) | RNN, LSTM·GRU, 문자 단위 RNN |
| [08. CNN](<08. CNN/>) | CNN과 심층 CNN을 이용한 MNIST 분류 |
| [09. NLP Basics](<09. NLP Basics/>) | 토큰화, 텍스트 전처리, 불용어 제거, 정규 표현식, 딥러닝 입력 전처리 |
| [11. Bag of Words and TF-IDF](<11. Bag of Words and TF-IDF/>) | Bag of Words, TF-IDF, 코사인 유사도, 유사도 지표 |
| [12. Embedding](<12. Embedding/>) | 원-핫 인코딩, 단어 임베딩, Word2Vec, GloVe·FastText, nn.Embedding, 사전 학습 임베딩, 단어 단위 RNN |
| [13. RNN CNN Text Classification](<13. RNN CNN Text Classification/>) | LSTM 네이버 리뷰 분류, GRU·1D CNN IMDB 분류, 사전 학습 임베딩 활용 |
| [14. Sequence Labeling](<14. Sequence Labeling/>) | BiLSTM 개체명 인식 |
| [15. Subword Tokenizer](<15. Subword Tokenizer/>) | BPE, SentencePiece, SubwordTextEncoder, Hugging Face 토크나이저 |
| [16. Sequence-to-Sequence](<16. Sequence-to-Sequence/>) | Seq2Seq, BLEU 평가 |
| [17. Attention Mechanism](<17. Attention Mechanism/>) | 어텐션을 적용한 Seq2Seq |
| [19. BERT](<19. BERT/>) | BERT 개요, 마스크 언어 모델, 다음 문장 예측 |
| [20. Fine-tuning BERT (Cls, Chatbot, MRC, NER, NLI)](<20. Fine-tuning BERT (Cls, Chatbot, MRC, NER, NLI)/>) | 한국어 금융 뉴스 분류, 자연어 추론, 개체명 인식, 기계 독해, 다중 레이블 분류, SBERT |
| [21. Fine-tuning GPT-2 (Cls, Chatbot, NLI)](<21. Fine-tuning GPT-2 (Cls, Chatbot, NLI)/>) | GPT 문장 생성, 금융 뉴스 감성 분류, KoGPT2 챗봇 |
| [22. BART AND T5](<22. BART AND T5/>) | BART·T5를 이용한 요약 |
| [23. OpenAI API](<23. OpenAI API/>) | GPT-4 API 호출과 응용 |
| [24. Basic RAG](<24. Basic RAG/>) | 임베딩, 텍스트 청킹, 대화 메모리, PDF 로딩, 벡터 데이터베이스, 금융 챗봇 |
| [25. Advanced RAG](<25. Advanced RAG/>) | LLM 기반 리랭커, Cross-Encoder 리랭커, HyDE |
| [26. LLM fine-tuning](<26. LLM fine-tuning/>) | 챗 템플릿, Llama 3 뉴스 요약·Qwen2 RAG 파인튜닝, RAG 데이터셋, 모델 병합·업로드, 평가 |
| [27. VLM fine-tuning](<27. VLM fine-tuning/>) | VLM 파인튜닝, 모델 병합·업로드, vLLM과 평가 |

`data/` 폴더에는 CSV 예시 데이터가 있습니다. 각 실습에서 별도로 내려받는 데이터와 모델도 있습니다.

## 권장 학습 순서

1. **파이토치·딥러닝 기초** — 01~08 폴더에서 텐서, 회귀, 신경망, RNN·CNN을 익힙니다.
2. **자연어 처리 기초** — 09, 11~15 폴더에서 전처리, 텍스트 표현, 임베딩, 분류, 토크나이저를 실습합니다.
3. **문장 생성과 사전 학습 모델** — 16~17, 19~22 폴더에서 Seq2Seq, 어텐션, BERT, GPT-2, BART·T5를 다룹니다.
4. **생성형 AI 응용** — 23~25 폴더에서 API 활용과 RAG를 실습합니다.
5. **모델 파인튜닝** — 26~27 폴더에서 LLM·VLM 학습, 병합, 업로드, 평가를 진행합니다.

## 실행 방법

### Google Colab

1. 학습할 주제의 `.ipynb` 파일을 선택합니다.
2. Colab에서 해당 노트북을 열거나 업로드합니다. 대응하는 `.py` 파일이 있는 경우 파일 상단의 원본 Colab 링크도 사용할 수 있습니다.
3. 설치·데이터 준비 셀부터 순서대로 실행합니다.
4. GPU를 사용하는 학습 예제는 Colab 런타임에서 GPU를 선택합니다.

`.py` 파일은 노트북에서 자동 변환된 예제이며, 일부에는 `!pip install` 등의 노트북 전용 명령이 포함되어 있습니다. 실습은 `.ipynb` 파일을 열어 셀 단위로 진행하는 것을 권장합니다.

### 로컬 환경

저장소 루트에서 가상환경을 만들고 의존성과 Jupyter를 설치합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab
```

macOS·Linux에서는 가상환경 활성화에 `source .venv/bin/activate`를 사용합니다.

JupyterLab에서 원하는 `.ipynb` 파일을 열고 셀을 순서대로 실행합니다. VS Code에서는 Python·Jupyter 확장을 설치하고 해당 가상환경을 노트북 커널로 선택할 수도 있습니다.

### 예제별 준비 사항

- `requirements.txt`에는 버전이 고정된 패키지가 나열되어 있습니다. Transformers, LangChain 등 추가 의존성은 각 노트북의 설치 셀을 확인하세요.
- 한국어 형태소 분석 예제는 사용하는 분석기에 따라 Java, MeCab 등의 별도 설치가 필요할 수 있습니다.
- 데이터·사전 학습 모델을 다운로드하는 셀은 네트워크 연결과 저장 공간이 필요합니다. 상대 경로를 사용하는 셀은 실행 작업 폴더를 확인하세요.
- OpenAI API 예제는 API 키를 준비하고 예제의 키 설정 부분을 자신의 환경에 맞게 변경해야 합니다. 호출에 따른 비용이 발생할 수 있습니다.
- 모델 파인튜닝은 모델 크기에 맞는 GPU 메모리가 필요합니다. 모델 다운로드·업로드에 인증이 필요한 경우 Hugging Face 계정과 토큰을 준비하세요.

