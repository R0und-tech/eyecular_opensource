import asyncio
import cv2
import time
import os
from gtts import gTTS
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from langchain_gigachat.chat_models import GigaChat
from langchain_core.messages import HumanMessage

class CameraProcessor:
    def __init__(self, gigachat_creds):
        self.gigachat_creds = gigachat_creds
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.llm = None
        self.is_analyzing = False
        self.last_analysis_time = 0
        self.analysis_interval = 10.0

    async def initialize_llm(self):
        self.llm = GigaChat(
            credentials=self.gigachat_creds,
            temperature=0.1,
            verify_ssl_certs=False,
            model="GigaChat-Pro",
            timeout=60
        )

    def list_available_cameras(self):
        available_cameras = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                backend = cap.getBackendName()
                resolution = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
                fps = cap.get(cv2.CAP_PROP_FPS)
                available_cameras.append({
                    'index': i,
                    'backend': backend,
                    'resolution': resolution,
                    'fps': fps
                })
            cap.release()
        return available_cameras

    def select_camera(self):
        cameras = self.list_available_cameras()
        if not cameras:
            return None
        
        for cam in cameras:
            print(f"{cam['index']} - Камера {cam['index']} ({cam['backend']}, {cam['resolution']})")
        
        while True:
            try:
                choice = input("\nВыберите номер камеры или 'a' для авто-выбора: ").strip().lower()
                if choice == 'a':
                    return cameras[0]['index']
                
                camera_index = int(choice)
                if any(cam['index'] == camera_index for cam in cameras):
                    return camera_index
            except ValueError:
                continue

    def setup_camera(self, camera_index):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            return None
        
        cap.set(cv2.CAP_PROP_FPS, 30)
        resolutions = [(1280, 720), (1024, 768), (800, 600), (640, 480)]
        
        for width, height in resolutions:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == width and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height:
                break
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        return cap

    def _save_frame(self, frame):
        try:
            temp_file = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
            temp_path = temp_file.name
            temp_file.close()
            success = cv2.imwrite(temp_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            return temp_path if success else None
        except Exception:
            return None

    def _analyze_frame_sync(self, frame):
        try:
            temp_image_path = self._save_frame(frame)
            if not temp_image_path:
                return None

            with open(temp_image_path, "rb") as f:
                file = self.llm.upload_file(f)
            
            response = self.llm.invoke([
                HumanMessage(
                    content="Что ты видишь? Опиши кратко, Начинай свой ответ так: Я вижу... Не используй в своем ответе такие слова как снимок, фотография, изображение и подобные! Это не фотография! Ты описываешь то, что ты реально видишь!",
                    additional_kwargs={"attachments": [file.id_]}
                )
            ]).content

            os.unlink(temp_image_path)
            return response
        except Exception:
            if temp_image_path and os.path.exists(temp_image_path):
                os.unlink(temp_image_path)
            return None

    async def analyze_frame(self, frame):
        if self.is_analyzing or not self.llm:
            return None
        
        self.is_analyzing = True
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(self.executor, self._analyze_frame_sync, frame)
            return result
        finally:
            self.is_analyzing = False

    # def _text_to_speech_sync(self, text):
    #     try:
    #         if len(text) > 500:
    #             text = text[:500] + "..."
    #
    #         tts = gTTS(text=text, lang='ru', slow=False)
    #         tts.save("temp_speech.mp3")
    #
    #         if os.name == 'nt':
    #             os.system("start /B temp_speech.mp3")
    #         else:
    #             os.system("afplay temp_speech.mp3 2>/dev/null &")
    #     except Exception:
    #         pass
    #
    # async def text_to_speech(self, text):
    #     loop = asyncio.get_event_loop()
    #     await loop.run_in_executor(self.executor, self._text_to_speech_sync, text)
    #
    # def cleanup_audio_files(self):
    #     try:
    #         if os.path.exists("temp_speech.mp3"):
    #             os.remove("temp_speech.mp3")
    #     except Exception:
    #         pass
    def _text_to_speech_sync(self, text):
        try:
            # Укорачиваем текст еще больше для экономии токенов
            if len(text) > 200:
                text = text[:200] + "..."

            tts = gTTS(text=text, lang='ru', slow=False)
            tts.save("temp_speech.mp3")

            if os.name == 'nt':
                os.system("start /B temp_speech.mp3")
            else:
                # Улучшенное воспроизведение для Linux
                os.system(
                    "which mpg123 >/dev/null 2>&1 && mpg123 -q temp_speech.mp3 || aplay temp_speech.mp3 2>/dev/null &")
        except Exception:
            pass

    async def text_to_speech(self, text):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self._text_to_speech_sync, text)

    def cleanup_audio_files(self):
        try:
            if os.path.exists("temp_speech.mp3"):
                os.remove("temp_speech.mp3")
        except Exception:
            pass

    async def process_camera_feed(self):
        camera_index = self.select_camera()
        if camera_index is None:
            return

        cap = self.setup_camera(camera_index)
        if cap is None:
            return

        try:
            await self.initialize_llm()
            frame_count = 0
            last_fps_time = time.time()
            fps_history = []

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                current_time = time.time()
                
                if current_time - last_fps_time >= 1.0:
                    fps = frame_count / (current_time - last_fps_time)
                    fps_history.append(fps)
                    avg_fps = sum(fps_history[-5:]) / len(fps_history[-5:]) if len(fps_history) >= 5 else fps
                    print(f"FPS: текущий {fps:.1f}, средний {avg_fps:.1f}")
                    frame_count = 0
                    last_fps_time = current_time

                cv2.imshow(f'Camera {camera_index} - Press Q to quit', frame)

                if current_time - self.last_analysis_time >= self.analysis_interval:
                    analysis_result = await self.analyze_frame(frame)
                    if analysis_result:
                        print(f"РЕЗУЛЬТАТ: {analysis_result}")
                        await self.text_to_speech(analysis_result)
                    self.last_analysis_time = current_time

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.cleanup_audio_files()
            self.executor.shutdown()

async def main():
    processor = CameraProcessor("Апи-ключ")
    await processor.process_camera_feed()

if __name__ == "__main__":
    os.environ['QT_QPA_PLATFORM'] = 'xcb'
    asyncio.run(main())
