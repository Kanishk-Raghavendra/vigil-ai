import os
import urllib.request

SAMPLE_CCTV_URL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4"
OUTPUT_PATH = "data/sample_cctv.mp4"

def download_cctv_sample():
    os.makedirs("data", exist_ok=True)
    if os.path.exists(OUTPUT_PATH) and os.path.getsize(OUTPUT_PATH) > 0:
        print(f"[CCTV Downloader] Sample CCTV video already exists at: {OUTPUT_PATH} ({os.path.getsize(OUTPUT_PATH)} bytes)")
        return OUTPUT_PATH
        
    print(f"[CCTV Downloader] Downloading public domain sample CCTV surveillance video from:\n  {SAMPLE_CCTV_URL}")
    try:
        urllib.request.urlretrieve(SAMPLE_CCTV_URL, OUTPUT_PATH)
        print(f"[CCTV Downloader] Download complete! Saved to: {OUTPUT_PATH} ({os.path.getsize(OUTPUT_PATH)} bytes)")
        return OUTPUT_PATH
    except Exception as e:
        print(f"[CCTV Downloader] Download failed: {e}")
        return None

if __name__ == "__main__":
    download_cctv_sample()
