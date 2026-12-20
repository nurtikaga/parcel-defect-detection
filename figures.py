"""Export visual evidence and a compact training summary from saved predictions."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from PIL import Image,ImageDraw,ImageFont,ImageOps
from classifier import DATA, ROOT, RUNS, TYPES, image_rgb, read_csv
from review_data import ACCEPTED

TYPE_NAMES={"dent":"Dent","tear":"Tear","wet_stain":"Wet stain","crushed_corner":"Crushed corner"}
CONDITIONS = {"real_0":"0% · real only","sdxl_50":"50% · diffusion","sdxl_75":"75% · diffusion",
              "classical_50":"50 added · classical","classical_150":"150 added · classical"}
INK="#152b42"
SUB="#51657c"
GRID="#dbe5ee"
PAPER="#f3f7fa"
ACCENT="#066b63"


def font(size,bold=False):
    path=Path("C:/Windows/Fonts")/("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default(size=size)


def center_image(canvas,image,rect):
    x,y,w,h=rect
    image=ImageOps.contain(image,(w,h),Image.Resampling.LANCZOS)
    canvas.paste(image,(x+(w-image.width)//2,y+(h-image.height)//2))


def draw_preview(favorites=()):
    rows=read_csv(ACCEPTED/"manifest.csv")
    exemplars=[]
    for defect in TYPES:
        candidates=[r for r in rows if r["defect_type"]==defect]
        preferred=[r for r in candidates if r["candidate"] in favorites]
        exemplars.append(preferred[0] if preferred else candidates[0])
    width,height=1416,836
    canvas=Image.new("RGB",(width,height),PAPER)
    draw=ImageDraw.Draw(canvas)
    draw.text((33,22),"Defects after diffusion inpainting",font=font(38,True),fill=INK)
    draw.text((35,78),"Top row · original photos      Bottom row · the same boxes after editing",font=font(22),fill=SUB)
    for i,row in enumerate(exemplars):
        x=28+i*346
        draw.rounded_rectangle((x,131,x+321,789),radius=14,fill="white",outline=GRID,width=2)
        draw.text((x+13,144),TYPE_NAMES[row["defect_type"]],font=font(25,True),fill=INK)
        before=image_rgb(DATA/row["base_file"])
        after=image_rgb(ACCEPTED/row["file"])
        with Image.open(ACCEPTED/row["mask"]) as mask:
            a,b,c,d=mask.getbbox()
        extent=min(*before.size,round(1.95*max(c-a,d-b)))
        lx=max(0,min(before.width-extent,(a+c-extent)//2))
        ly=max(0,min(before.height-extent,(b+d-extent)//2))
        crop=(lx,ly,lx+extent,ly+extent)
        center_image(canvas,before.crop(crop),(x+10,191,301,256))
        center_image(canvas,after.crop(crop),(x+10,455,301,256))
        draw.text((x+14,733),f"File {row['file'][:3]} · mask in the dataset",font=font(16),fill=SUB)
    draw.text((32,807),"Pixels outside the mask are unchanged from the original photo.",font=font(18),fill=SUB)
    canvas.save(RUNS/"synthetic_examples.jpg",quality=95)


def draw_scores():
    data=read_csv(RUNS/"validation_summary.csv")
    cols=("recall_mean","recall_dent_mean","recall_tear_mean","recall_wet_stain_mean","recall_crushed_corner_mean")
    headers=("All val","Dent","Tear","Wet stain","Crushed corner")
    canvas=Image.new("RGB",(1320,554),PAPER)
    draw=ImageDraw.Draw(canvas)
    draw.text((34,27),"Recall on real validation photos",font=font(39,True),fill=INK)
    draw.text((35,84),"Mean over three seeds at 5% false alarms · higher is better",font=font(22),fill=SUB)
    draw.rounded_rectangle((35,143,1280,485),radius=15,fill="white",outline=GRID,width=2)
    x0=351
    step=180
    for i,head in enumerate(headers):
        draw.text((x0+i*step,164),head,font=font(20,True),fill=SUB)
    for j,row in enumerate(data):
        y=221+j*62
        draw.line((70,y-13,1247,y-13),fill=GRID,width=1)
        draw.text((69,y),CONDITIONS[row["condition"]],font=font(21,True),fill=INK)
        for i,col in enumerate(cols):
            value=float(row[col])
            x=x0+i*step
            glow=int(248-min(value,.8)*114)
            draw.rounded_rectangle((x,y-3,x+130,y+34),radius=9,fill=(glow,249,245))
            draw.text((x+11,y-2),f"{value*100:.1f}%",font=font(25,True),fill=ACCENT if i==0 else INK)
    draw.text((36,505),"The classical augmentation control adds as many images as the best synthetic mix.",font=font(18),fill=SUB)
    canvas.save(RUNS/"validation_recall.png")


def draw_failures():
    lock=json.loads((RUNS/"locked_validation_selection.json").read_text(encoding="utf8"))
    winner=lock["best_synthetic"]
    model_rows={seed:{r["file"]:r for r in read_csv(RUNS/f"{winner}_{seed}.csv")} for seed in lock["seeds"]}
    candidates=[]
    for defect in TYPES:
        least=sorted(
            (r["file"] for r in model_rows[lock["seeds"][0]].values() if r["defect_type"]==defect),
            key=lambda p: sum(int(seed_rows[p]["predicted"]) for seed_rows in model_rows.values())
        )
        candidates.extend((defect,path) for path in least[:2] if any(int(rows[path]["predicted"])==0 for rows in model_rows.values()))
    if not candidates:
        return
    width,step=1280,310
    canvas=Image.new("RGB",(width,680),PAPER)
    draw=ImageDraw.Draw(canvas)
    draw.text((24,22),"Borderline and missed defects",font=font(33,True),fill=INK)
    draw.text((25,70),f"Real val photos · {CONDITIONS[winner]} · detections across three seeds",font=font(21),fill=SUB)
    for i,(defect,path) in enumerate(candidates):
        x=22+(i%4)*step
        y=115+(i//4)*274
        draw.rounded_rectangle((x,y,x+286,y+253),radius=13,fill="white",outline=GRID,width=2)
        center_image(canvas,image_rgb(DATA/path),(x+9,y+7,267,198))
        hits=sum(int(rows[path]["predicted"]) for rows in model_rows.values())
        draw.text((x+13,y+212),f"{TYPE_NAMES[defect]} · {hits}/3",font=font(20,True),fill=INK)
    canvas.save(RUNS/"validation_misses.jpg",quality=93)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--favorites",nargs="*",default=())
    parser.add_argument("--preview-only",action="store_true")
    flags=parser.parse_args()
    draw_preview(flags.favorites)
    if not flags.preview_only:
        draw_scores()
        draw_failures()

