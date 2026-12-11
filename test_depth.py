import cv2
import numpy as np
from ultralytics import YOLO
from src.depth_severity import depth_map, depth_residual, severity

IMG_PATH = r"D:\nightsight-reroute\test_frame.jpeg"   # match your exact file name
WEIGHTS = r"D:\nightsight-reroute\runs\detect\pothole_v1\weights\best.pt"  # keep whatever path worked before

frame = cv2.imread(IMG_PATH)
assert frame is not None, f"Could not read image at {IMG_PATH}"
print("frame shape:", frame.shape)

model = YOLO(WEIGHTS)
res = model(frame, conf=0.25)[0]

dmap = depth_map(frame)
resid = depth_residual(dmap)

for b in res.boxes.xyxy.cpu().numpy():
    sev, ds, af = severity(dmap, b, frame.shape, resid=resid, debug=True)
    print(f"box={b.astype(int)}  severity={sev:.2f}  depth_score={ds:.2f}  area={af:.4f}")

# save pictures to check: depth map, and residual (blue = dip, red = bump)
cv2.imwrite("depth_vis.png", (dmap * 255).astype("uint8"))
vis = np.clip((resid + 0.3) / 0.6, 0, 1)
cv2.imwrite("resid_vis.png", cv2.applyColorMap((vis * 255).astype("uint8"), cv2.COLORMAP_JET))