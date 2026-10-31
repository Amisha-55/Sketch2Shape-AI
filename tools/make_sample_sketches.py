"""Create ORIGINAL synthetic 2D line drawings, not generated/reconstructed 3D assets."""
from pathlib import Path
from PIL import Image, ImageDraw

def make_samples(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("mug", "chair", "vase"):
        path = root / (name + ".png")
        if path.exists():
            continue
        image = Image.new("RGB", (512, 512), "white")
        d = ImageDraw.Draw(image)
        if name == "mug":
            d.arc((290, 165, 435, 335), 260, 100, fill="black", width=8)
            d.arc((310, 195, 402, 303), 260, 100, fill="black", width=6)
            d.line([(125, 170), (135, 350)], fill="black", width=7)
            d.line([(325, 170), (315, 350)], fill="black", width=7)
            d.arc((135, 320, 315, 390), 0, 180, fill="black", width=7)
            d.ellipse((125, 130, 325, 208), outline="black", width=7)
            d.arc((148, 151, 303, 197), 0, 180, fill="black", width=3)
        elif name == "chair":
            d.line([(155, 240), (145, 80), (315, 80), (325, 240)], fill="black", width=8)
            d.line([(158, 130), (313, 130)], fill="black", width=6)
            d.polygon([(120, 275), (180, 230), (335, 230), (385, 275)], outline="black", width=7)
            for start, end in [((127,275),(115,425)),((377,275),(390,425)),((180,235),(180,370)),((332,235),(335,370))]:
                d.line([start,end], fill="black", width=8)
        else:
            d.ellipse((195, 85, 315, 115), outline="black", width=6)
            d.line([(195,100),(200,190),(150,275),(155,360),(195,405),(315,405),(355,360),(360,275),(310,190),(315,100)], fill="black", width=7)
            d.arc((195,385,315,425),0,180,fill="black",width=6)
        image.save(path)
    (root/"README.md").write_text(
        "# Original example sketches\n\nThese three 512px line drawings were created with Pillow by tools/make_sample_sketches.py. "
        "They are newly authored 2D INPUTS, not reconstructed assets or evidence of model success. "
        "No 3D output exists until an actual free service generates one and it passes validation.\n", encoding="utf-8")

if __name__ == "__main__":
    make_samples(Path("examples/inputs"))
