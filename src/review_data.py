"""Build review sheets from generated candidates and record the accepted training set."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

from classifier import DATA, ROOT, TYPES, Example, image_rgb, read_csv, write_csv
from inpaint import CANDIDATES, Job, generate, get_pipeline, render

REVIEW = ROOT/"review"
ACCEPTED = ROOT/"data"/"synthetic"/"sdxl"
QUOTAS = {"dent":13,"tear":13,"wet_stain":12,"crushed_corner":12}
FONT = Path("C:/Windows/Fonts/segoeuib.ttf")


def font(size):
    return ImageFont.truetype(str(FONT),size) if FONT.exists() else ImageFont.load_default(size=size)


def tile(canvas, image, rect):
    x,y,width,height = rect
    image = ImageOps.contain(image,(width,height),Image.Resampling.LANCZOS)
    canvas.paste(image,(x+(width-image.width)//2,y+(height-image.height)//2))


def metadata(prefix=None):
    return sorted(
        [json.loads(p.read_text(encoding="utf8")) for p in CANDIDATES.glob(f"{prefix or ''}*.json")],
        key=lambda row: row["name"],
    )


def contact_sheet(rows, path, columns=4, width=300, height=208):
    surface=Image.new("RGB",(width*columns,height*((len(rows)+columns-1)//columns)+44),"#eff3f7")
    draw=ImageDraw.Draw(surface)
    draw.text((12,11),"Diffusion · original patch / result",fill="#16314f",font=font(18))
    for i,row in enumerate(rows):
        x,y = width*(i%columns),44+height*(i//columns)
        orig = image_rgb(DATA / row["base_file"])
        final = image_rgb(CANDIDATES / f"{row['name']}.png")
        bx,by,bxx,byy = row["mask_bounds"]
        cx,cy,cxx,cyy = row["crop"]
        w=max(bxx-bx,byy-by)
        # Show a close view spanning the edited patch and its real surroundings.
        extent=min(cxx-cx,max(round(w*1.59),60))
        lx=max(0,min(orig.width-extent,(bx+bxx-extent)//2))
        ly=max(0,min(orig.height-extent,(by+byy-extent)//2))
        detail = lx,ly,lx+extent,ly+extent
        result = final.crop(detail)
        tile(surface,orig.crop(detail),(x+5,y+5,width//2-8,height-39))
        tile(surface,result,(x+width//2+2,y+5,width//2-8,height-39))
        mode=row.get("mode",row["preset"])
        stem=Path(row["base_file"]).stem[-6:]
        draw.text((x+8,y+height-34),f"{row['name']}   {stem}   {mode}",font=font(15),fill="#203950")
    surface.save(path,quality=93)


def sheets(prefix):
    rows=metadata(prefix)
    if not rows:
        raise ValueError(f"No candidates for {prefix}")
    for defect in TYPES:
        chosen=[r for r in rows if r["defect_type"]==defect]
        for start in range(0,len(chosen),24):
            suffix=defect+f"_{start//24+1}.jpg"
            path=REVIEW/f"{prefix}_{suffix}"
            contact_sheet(chosen[start:start+24],path)
            print(path)


def accepted_ids(path):
    entries = read_csv(path)
    approved = [r["candidate"] for r in entries if r["status"]=="accept"]
    if len(approved)!=len(set(approved)):
        raise ValueError("Duplicate accepted candidate IDs.")
    return approved


def select_order(pool, accepted):
    rows = {r["name"]: r for r in pool}
    approved = [rows[name] for name in accepted]
    by_type = defaultdict(list)
    for name in TYPES:
        filtered = [r for r in approved if r["defect_type"]==name]
        need = QUOTAS[name]*3
        if len(filtered)<need:
            raise ValueError(f"Only {len(filtered)} accepted {name} candidates for {need} requested.")
        by_type[name]=filtered
    # Build three equal subtype blocks. Prefer different base photos within each block.
    rng = random.Random(6214)
    chosen = []
    base_counts = Counter()
    for block in range(1,4):
        used = set()
        current = []
        for label in TYPES:
            target_bc = 4 if QUOTAS[label]==13 else 3
            samples = []
            for index in range(QUOTAS[label]):
                eligible = by_type[label]
                source = "bc" if index<target_bc else "nb"
                alternative = [r for r in eligible if r["source"]==source] or eligible
                row = min(alternative,key=lambda r:(r["base_file"] in used,
                                                    base_counts[r["base_file"]],
                                                    approved.index(r)))
                samples.append(row)
                eligible.remove(row)
                used.add(row["base_file"])
                base_counts[row["base_file"]]+=1
            current.extend(samples)
        rng.shuffle(current)
        chosen.extend((block,row) for row in current)
    return chosen


def make_dataset(selected_path):
    approved = accepted_ids(selected_path)
    chosen = select_order(metadata(),approved)
    ACCEPTED.mkdir(parents=True,exist_ok=True)
    (ACCEPTED/"masks").mkdir(exist_ok=True)
    source_rows={row["file"]:row for row in read_csv(DATA/"manifest.csv")}
    manifest=[]
    for index,(block,row) in enumerate(chosen,1):
        ident=row["name"]
        source=source_rows[row["base_file"]]
        assert source["split"]=="train"
        donor=source_rows.get(row.get("donor_file",""))
        if donor:
            assert donor["split"]=="train" and donor["defect_type"]==row["defect_type"]
        if row.get("mode")=="variant":
            assert source["label"]=="damaged" and source["defect_type"]==row["defect_type"]
        else:
            assert source["label"]=="intact"
        file=f"{index:03}_{row['defect_type']}.png"
        mask=f"masks/{index:03}.png"
        shutil.copyfile(CANDIDATES/f"{ident}.png", ACCEPTED/file)
        shutil.copyfile(CANDIDATES/f"{ident}_mask.png",ACCEPTED/mask)
        manifest.append(dict(file=file, mask=mask, block=block, split="train", label="damaged", is_synthetic=1,
                             defect_type=row["defect_type"],method=row["method"], candidate=ident,
                             base_file=row["base_file"],base_label=source["label"],source_url=source["source"],group_id=source["group_id"],
                             donor_file=row.get("donor_file",""),donor_url=donor["source"] if donor else "",
                             donor_crop=json.dumps(row.get("donor_crop",[])),mode=row.get("mode","plain"),
                             geometry_seed=row.get("geometry_seed",row["seed"]),
                             masked_delta_from_guide=row.get("masked_delta_from_guide",""),
                             model=row["model"], model_revision=row["model_revision"], seed=row["seed"],
                             preset=row["preset"],size=row["resolution"], steps=row["steps"], strength=row["strength"],
                             guidance=row["guidance"], prompt=row["prompt"],negative_prompt=row["negative_prompt"],
                             box_quad=json.dumps(row["box_quad"]), crop=json.dumps(row["crop"]), corner=row["corner"], wave=row["wave"],
                             prompt_variant=row["prompt_variant"], masked_mean_abs_rgb_delta=row["masked_mean_abs_rgb_delta"]))
    assert len(manifest)==150
    write_csv(ACCEPTED/"manifest.csv",manifest)
    verify_dataset()
    return manifest


def verify_dataset():
    rows=read_csv(ACCEPTED/"manifest.csv")
    assert len(rows)==150
    assert len({sha256((ACCEPTED/r["file"]).read_bytes()).digest() for r in rows})==150
    orig_by_group={r["file"]:r["group_id"] for r in read_csv(DATA/"manifest.csv") if r["split"]=="train"}
    for block in range(1,4):
        assert Counter(r["defect_type"] for r in rows if int(r["block"])==block)==QUOTAS
    for r in rows:
        assert orig_by_group[r["base_file"]]==r["group_id"]
        if r["donor_file"]:
            assert r["donor_file"] in orig_by_group
            assert float(r["masked_delta_from_guide"])>1.0
        base=np.asarray(image_rgb(DATA/r["base_file"]))
        out=np.asarray(image_rgb(ACCEPTED/r["file"]))
        with Image.open(ACCEPTED/r["mask"]) as file:
            mask=np.asarray(file.convert("L"))!=0
        assert np.any(mask)
        assert np.array_equal(base[~mask],out[~mask]),r["file"]
        assert np.any(base[mask]!=out[mask]),r["file"]
    print(f"Verified 150 images, all edits inside masks, {len({r['base_file'] for r in rows})} base photos.")
    return rows


def examples(count):
    if count not in (50,150):
        raise ValueError("A synthetic mix must use 50 or 150 selected images.")
    rows=read_csv(ACCEPTED/"manifest.csv")[:count]
    assert len(rows)==count and all(r["is_synthetic"]=="1" for r in rows)
    return [Example(ACCEPTED/r["file"],1,r["defect_type"],r["group_id"]) for r in rows]


def reproduce_row(row, destination, pipe, revision):
    quad = tuple(tuple(p) for p in json.loads(row["box_quad"]))
    if revision!=row["model_revision"]:
        raise ValueError("Cached diffusion revision differs from the recipe.")
    if row["mode"] in ("transfer","variant"):
        from guided import GuidedJob,render_guided
        job = GuidedJob(row["candidate"],row["defect_type"],row["base_file"],"from_manifest",quad,
                        int(row["seed"]),row["preset"],int(row["prompt_variant"]),int(row["corner"]),int(row["wave"]),
                        row["mode"],row["donor_file"],tuple(json.loads(row["donor_crop"])),int(row["geometry_seed"]))
        render_guided(job,pipe,revision,row["model"],Path(destination),recipe=row)
    else:
        job = Job(row["candidate"],row["defect_type"],row["base_file"],"from_manifest",quad,
                  int(row["seed"]),row["preset"],int(row["prompt_variant"]),int(row["corner"]),int(row["wave"]))
        render(job,pipe,revision,Path(destination),model=row["model"],recipe=row)


def regenerate_selected(destination, count=150):
    """Regenerate the first accepted images without reloading SDXL for each recipe."""
    rows=read_csv(ACCEPTED/"manifest.csv")
    if not 1<=count<=len(rows):
        raise ValueError("The replay count must fit the selected collection.")
    models={r["model"] for r in rows[:count]}
    if len(models)!=1:
        raise ValueError("The selected recipes must use one diffusion checkpoint.")
    pipe,revision=get_pipeline(models.pop())
    for i,row in enumerate(rows[:count],1):
        reproduce_row(row,Path(destination),pipe,revision)
        print(f"Reproduced {i}/{count}: {row['candidate']}",flush=True)


def regenerate_one(file, destination):
    row=next(r for r in read_csv(ACCEPTED/"manifest.csv") if r["file"]==file)
    pipe,revision=get_pipeline(row["model"])
    reproduce_row(row,Path(destination),pipe,revision)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    task=parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--sheets")
    task.add_argument("--finalize",type=Path)
    task.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.sheets:
        sheets(args.sheets)
    elif args.finalize:
        make_dataset(args.finalize)
    else:
        verify_dataset()

