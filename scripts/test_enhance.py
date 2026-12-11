import sys, time
sys.path.insert(0, ".")
from PIL import Image
from src.vision.enhance import LowLightEnhancer

path = sys.argv[1]
enh = LowLightEnhancer()
img = Image.open(path)

t = time.time()
out = enh.enhance(img)
print(f"Enhance time: {time.time() - t:.2f}s, output size {out.size}")

img.save("results/original_test.jpg")
out.save("results/enhanced_test.jpg")
print("Saved results/original_test.jpg and results/enhanced_test.jpg")
