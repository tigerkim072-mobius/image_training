from ultralytics import YOLO

def train_model():
    # 1. 사전 학습된 모델 로드 (n: nano, s: small, m: medium - 속도와 정확도 균형에 맞게 선택)
    model = YOLO("yolo11n.pt")

    # 2. 모델 학습 실행
    results = model.train(
        data="dataset/data.yaml",  # 데이터 설정 파일 경로
        epochs=100,                # 전체 데이터셋 반복 학습 횟수
        imgsz=640,                 # 입력 이미지 해상도
        batch=16,                  # 배치 크기 (GPU 메모리에 따라 조절)
        device=0,                  # GPU 사용 시 0, CPU만 사용할 경우 'cpu'
        project="runs/train",      # 결과 저장 상위 폴더
        name="custom_model",       # 실험 이름
        patience=20                # 20 epoch 동안 성능 향상이 없으면 조기 종료
    )
    print("학습 완료. 최적 가중치 경로: runs/train/custom_model/weights/best.pt")

if __name__ == "__main__":
    train_model()