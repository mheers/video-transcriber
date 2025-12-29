import cv2
import easyocr
import os

class NameDetector:
    def __init__(self, languages=['de']):
        self.reader = easyocr.Reader(languages)
        
    def detect_names_in_frame(self, frame):
        # We can optimize by cropping to the lower third or specific areas where names usually appear
        height, width, _ = frame.shape
        roi = frame[int(height*0.7):height, :] # Bottom 30% of the screen
        
        results = self.reader.readtext(roi)
        names = []
        for (bbox, text, prob) in results:
            if prob > 0.5: # Confidence threshold
                # Filter for typical name patterns if possible, or just return all detected text
                names.append(text)
        return names

    def scan_video_for_names(self, video_path, interval_seconds=5):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps * interval_seconds)
        
        # We store results with timestamps to correlate with speakers
        ocr_results = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps
                names = self.detect_names_in_frame(frame)
                if names:
                    ocr_results.append({
                        "timestamp": timestamp,
                        "names": names
                    })
            
            frame_count += 1
            
        cap.release()
        return ocr_results

if __name__ == "__main__":
    # Test on a frame if needed
    pass
