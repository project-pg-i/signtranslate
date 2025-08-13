import cv2
import subprocess
import sys

# === CONFIG ===
DROIDCAM_URL = "http://192.168.1.8:4747/video"  # Change if needed
MAIN_SCRIPT = "sign_translate.py"  # Your main script filename
MAX_LOCAL_INDEX = 5  # How many local devices to check

def test_camera_source(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return False
    ret, frame = cap.read()
    cap.release()
    return ret and frame is not None

def main():
    print("=== Smoke Test: Camera Availability ===")
    working_source = None

    # Check local cameras
    for idx in range(MAX_LOCAL_INDEX):
        if test_camera_source(idx):
            print(f"[PASS] Local Camera Index {idx} - Works")
            working_source = idx
            break
        else:
            print(f"[FAIL] Local Camera Index {idx} - Cannot open")

    # If no local camera found, try DroidCam
    if working_source is None:
        if test_camera_source(DROIDCAM_URL):
            print(f"[PASS] DroidCam Stream - Works ({DROIDCAM_URL})")
            working_source = DROIDCAM_URL
        else:
            print("[FAIL] No working camera found!")
            sys.exit(1)

    # Launch main script with detected camera source
    print(f"\n[INFO] Launching {MAIN_SCRIPT} with source: {working_source}")
    subprocess.run([sys.executable, MAIN_SCRIPT, str(working_source)])

if __name__ == "__main__":
    main()
