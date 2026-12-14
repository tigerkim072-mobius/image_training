import cv2
from ultralytics import YOLO

def run_inference(video_source=0, model_path="runs/train/custom_model/weights/best.pt"):
    # 1. 학습된 모델 로드
    model = YOLO(model_path)

    # 2. 비디오 입력 열기 (0: 웹캠, "test.mp4": 동영상 파일, "rtsp://...": IP 카메라)
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_source}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 3. 프레임 단위 추론 실행 (conf: 신뢰도 임계값)
        results = model.predict(source=frame, conf=0.5, verbose=False)

        # 4. 탐지 결과(바운딩 박스, 클래스명, 확률)를 프레임에 시각화
        annotated_frame = results[0].plot()

        # 5. 개별 탐지 좌표 데이터 활용 예시
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # 필요 시 좌표 DB 저장, 알람 트리거, 영역 침입 판별 로직 추가

        # 6. 화면 출력 ('q' 키를 누르면 종료)
        cv2.imshow("Video Recognition", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 동영상 파일 테스트 시: run_inference(video_source="sample.mp4")
    run_inference(video_source=0)