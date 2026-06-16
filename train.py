from ultralytics import YOLOMM
import warnings

warnings.filterwarnings('ignore',category=UserWarning)

if __name__ == '__main__':

      model = YOLOMM(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/ours/weights/last.pt')
      model.train(data=r'/root/autodl-tmp/yolov11/M3FD_split/data.yaml',
            task='detect',
            imgsz=640,
            epochs=300,
            device='0',
            batch=8,
            workers=8,
            optimizer='SGD',
            resume=True,
            cache=False,
            project='runs/train',
            name='ours',
            )

