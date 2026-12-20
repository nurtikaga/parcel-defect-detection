"""Create the matched control from the original training photographs."""
from collections import Counter
import json
from pathlib import Path
import random

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

from classifier import DATA, ROOT, Example, image_rgb, read_csv, real_data, write_csv
from inpaint import Job, make_mask, site_data
from review_data import examples

REGIONS = json.loads((ROOT/"data"/"annotations"/"regions.json").read_text(encoding="utf8"))["defect_regions"]
GENERATED = ROOT/"data"/"synthetic"


def path_name(example):
    return example.path.relative_to(DATA).as_posix()


def scaled_box(box, image):
    return tuple(round(x*size) for x,size in zip(box,(*image.size,*image.size)))


def paste_real(patch, base, job):
    mask = make_mask(job,base.size)
    bounds = mask.getbbox()
    w,h = bounds[2]-bounds[0],bounds[3]-bounds[1]
    patch = patch.resize((w,h),Image.Resampling.LANCZOS)
    local = mask.crop(bounds)
    feather = ImageChops.multiply(local,local.filter(ImageFilter.GaussianBlur(max(1,min(w,h)*.055))))
    result = base.copy()
    result.paste(patch,bounds[:2],feather)
    return result


def classical(count):
    rows = examples(count)
    output = GENERATED/f"classical_{count}"
    output.mkdir(parents=True,exist_ok=True)
    target_manifest=output/"manifest.csv"
    if target_manifest.exists():
        existing = read_csv(target_manifest)
        if len(existing)==count and all((output/r["file"]).exists() for r in existing):
            return [Example(output/r["file"],1,r["defect_type"],r["group_id"]) for r in existing]
    sites=list(site_data().values())
    donors=[r for r in real_data()["train"] if r.label]
    planned=[]
    for index,row in enumerate(rows,1):
        seed=63357+index
        rng=random.Random(seed)
        defect=row.defect
        choice=[x for x in donors if x.defect==defect]
        method=("flip","crop","color_jitter","copy_paste")[(index-1)%4]
        if method=="copy_paste":
            choice=[x for x in choice if path_name(x) in REGIONS]
        donor=rng.choice(choice)
        donor_file=path_name(donor)
        base_file=donor_file
        group=donor.group
        image=image_rgb(donor.path)
        if method=="flip":
            image=ImageOps.mirror(image)
        elif method=="crop":
            w,h=image.size
            margin=rng.uniform(.025,.075)
            image=image.crop((round(w*margin),round(h*margin),round(w*(1-margin)),round(h*(1-margin))))
            image=image.resize((w,h),Image.Resampling.LANCZOS)
        elif method=="color_jitter":
            image=ImageEnhance.Brightness(image).enhance(rng.uniform(.78,1.24))
            image=ImageEnhance.Contrast(image).enhance(rng.uniform(.83,1.18))
            image=ImageEnhance.Color(image).enhance(rng.uniform(.86,1.16))
        else:
            patch=image.crop(scaled_box(REGIONS[donor_file],image))
            base_file,source,quad,group=rng.choice(sites)
            base=image_rgb(DATA/base_file)
            job=Job(f"classical_{index}",defect,base_file,source,quad,seed,"standard",0,rng.randrange(4),0)
            image=paste_real(patch,base,job)
        filename=f"{index:03}_{defect}.png"
        image.save(output/filename,compress_level=3)
        planned.append(dict(file=filename,split="train",label="damaged",defect_type=defect,is_augmented=1,
                            is_diffusion=0,method=method,base_file=base_file,donor_file=donor_file,seed=seed,group_id=group))
    assert Counter(r["defect_type"] for r in planned)==Counter(r.defect for r in rows)
    write_csv(target_manifest,planned)
    print(f"Saved {count} matched classical augmentations.",flush=True)
    return [Example(output/r["file"],1,r["defect_type"],r["group_id"]) for r in planned]

