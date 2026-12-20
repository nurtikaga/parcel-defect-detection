"""Generate defect-guided SDXL variants after screening the prompt-only pilot."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image,ImageChops,ImageDraw,ImageFilter,ImageOps
import torch

from classifier import DATA, ROOT, TYPES, image_rgb, read_csv
from inpaint import (
    CANDIDATES, DESCRIPTION, MODEL, NEGATIVE, TYPE_CODE, Job, get_pipeline, make_mask, site_data, square_crop,
)

REGIONS=json.loads((ROOT/"data"/"annotations"/"regions.json").read_text(encoding="utf-8-sig"))["defect_regions"]
FACE_DONORS={
    "dent":(2,4,6,7,8,9,10,11,12,13),
    "tear":(1,2,3,5,6,7,8,9,10,12,13),
    "wet_stain":(1,5,6,7,9,11),
    "crushed_corner":(1,2,3,5,6,7,8,9,10,11,12),
}
TRANSFER_DONORS={
    "dent":(2,6,7,10,11,12,13),
    "tear":(2,3,6,7,8,10,12),
    "wet_stain":(5,6,7,9,11),
    "crushed_corner":(3,4,7,8,10,12),
}
TIGHT_CROPS={
    ("dent",4):(.46,.46,.66,.90),
    ("dent",7):(.24,.43,.76,.81),
    ("dent",13):(.25,.13,.79,.43),
    ("tear",6):(.61,.29,.89,.69),
    ("tear",8):(.19,.27,.68,.68),
    ("tear",10):(.20,.43,.57,.75),
    ("wet_stain",5):(.23,.22,.82,.64),
    ("wet_stain",6):(.37,.52,.59,.80),
    ("wet_stain",9):(.38,.39,.63,.62),
    ("wet_stain",11):(.48,.40,.77,.68),
    ("crushed_corner",3):(.30,.33,.65,.65),
    ("crushed_corner",4):(.20,.35,.51,.73),
    ("crushed_corner",7):(.13,.18,.53,.54),
    ("crushed_corner",8):(.10,.16,.52,.61),
    ("crushed_corner",10):(.14,.07,.56,.44),
    ("crushed_corner",12):(.54,.66,.93,.94),
}
MODE_STRENGTH={
    "transfer":{"dent":.56,"tear":.53,"wet_stain":.46,"crushed_corner":.56},
    "variant":{"dent":.61,"tear":.59,"wet_stain":.55,"crushed_corner":.61},
}
PROMPTS={
    "dent":"Visible inward impact dent in the cardboard panel, compressed creases and short angled fold shadows across original kraft paper.",
    "tear":"Visible jagged rip through corrugated cardboard, natural papery frayed edges, a short dark slit with torn kraft fibers.",
    "wet_stain":"Irregular brown patch of damp cardboard with a visible water tide mark, dark soaked fibers and the same cardboard texture.",
    "crushed_corner":"Visibly crushed and buckled carton corner, compressed adjacent edges and creased corrugated kraft board.",
}


@dataclass(frozen=True)
class GuidedJob:
    name: str
    defect_type: str
    base_file: str
    source: str
    box_quad: tuple
    seed: int
    preset: str
    prompt_variant: int
    corner: int
    wave: int
    mode: str
    donor_file: str
    donor_crop: tuple
    geometry_seed: int


def donor_paths():
    values={k:{} for k in TYPES}
    for row in read_csv(DATA/"manifest.csv"):
        p=row["file"]
        if p in REGIONS and row["split"]=="train":
            values[row["defect_type"]][int(Path(p).stem.split("_")[-2])]=p
    return values


def number_order(keys, count, rng, shift=0):
    keys=list(keys)
    for offset in range(0,count,len(keys)):
        sample=rng.sample(keys,len(keys))
        if shift and offset==0:
            sample=sample[shift%len(sample):]+sample[:shift%len(sample)]
        yield from sample[:min(len(sample),count-offset)]


def plan_jobs(wave,count,defects,preset,mode,model_key,pilot=False):
    sites=site_data()
    refs=donor_paths()
    label_sources={r["file"]:r for r in read_csv(DATA/"manifest.csv")}
    for defect in defects:
        kind=TYPES.index(defect)
        rng=random.Random(9934181+kind*91271+wave*1447)
        clean_transfer=TRANSFER_DONORS[defect]
        if preset=="guided_texture":
            if defect=="wet_stain":
                clean_transfer=(5,5,6,7,9,11)
            elif defect=="dent":
                clean_transfer=(6,7,10,11,12,13)
        transfer_order=list(number_order(clean_transfer,count,rng))
        variant_order=list(number_order(FACE_DONORS[defect],count,rng))
        plain_bases={5,7,8,9,12,14,15,18,20,21,23,26,30,31,33,34,36,38,39,40,41,42,
                     46,47,48,49,50,51,54,55,56,59,60,61,62,63,64,66,67,68,70,71,72,77,78,
                     79,81,82,84,85,87,90,91,92,93,94,96,97,98,99}
        by_source={s:list(number_order([idx for idx,row in sites.items() if row[1]==s and idx in plain_bases],count,rng)) for s in ("nb","bc")}
        for i in range(count):
            chosen = ("variant" if i%5 in (1,4) else "transfer") if mode=="mix" else mode
            if not pilot and mode=="mix":
                variants={"dent":{0,2,4,6,8,9},"tear":{1,3,5,8},"wet_stain":{2,5,9},"crushed_corner":{0,1,2,4,5,6,8}}
                chosen="variant" if i%10 in variants[defect] else "transfer"
                if preset=="guided_texture" and defect in ("dent","wet_stain"):
                    chosen="variant" if i%10 in (1,4,8) else "transfer"
            guide = variant_order[i] if chosen=="variant" else transfer_order[i]
            donor=refs[defect][guide]
            src = "bc" if i%10 in (0,3,7) else "nb"
            position=None
            if chosen=="transfer":
                position=by_source[src][i]
                base,source,quad,_=sites[position]
                box=TIGHT_CROPS.get((defect,guide),tuple(REGIONS[donor]))
            else:
                base=donor
                source="nb" if "new-box-dataset" in label_sources[base]["source"] else "bc"
                box=tuple(REGIONS[donor])
                a,b,c,d=box
                quad=((a,b),(c,b),(c,d),(a,d))
            name=f"{'g' if model_key=='sdxl' else 'f'}{wave:02}_{TYPE_CODE[defect]}_{i+1:03}"
            seed=rng.randrange(2**32)
            job=GuidedJob(name,defect,base,source,quad,seed,preset,i%3,rng.randrange(4),
                          wave,chosen,donor,tuple(box),rng.randrange(2**32))
            if chosen=="transfer" and not pilot and defect!="crushed_corner":
                job=replace(job,geometry_seed=plainest_site(job))
            yield job


def plainest_site(job):
    base=image_rgb(DATA/job.base_file)
    rgb=np.asarray(base,dtype=np.float32)/255
    gray=rgb@np.array([.23,.65,.12],np.float32)
    edges=np.abs(gray-np.roll(gray,1,axis=0))+np.abs(gray-np.roll(gray,1,axis=1))
    rng=random.Random(job.geometry_seed)
    seeds=[job.geometry_seed]+[rng.randrange(2**32) for _ in range(7)]
    def cost(seed):
        trace=Job(job.name,job.defect_type,job.base_file,job.source,job.box_quad,seed,
                  job.preset,job.prompt_variant,job.corner,job.wave)
        region=np.asarray(make_mask(trace,base.size))>0
        luminance=gray[region]
        return float(np.quantile(edges[region],.90)*2
                     + (np.quantile(luminance,.90)-np.quantile(luminance,.10))*.75
                     + ((luminance<.18)|(luminance>.86)).mean()*.19)
    return min(seeds,key=cost)


def as_bounds(box,size):
    return tuple(round(n*side) for n,side in zip(box,(*size,*size)))


def variant_mask(job,im):
    x,y,xx,yy=as_bounds(job.donor_crop,im.size)
    w,h=xx-x,yy-y
    rng=random.Random(job.geometry_seed)
    steer = rng.uniform(-.09,.09)
    mid_x,mid_y=(x+xx)/2+w*steer,(y+yy)/2+h*steer
    radius_x,radius_y=w*rng.uniform(.51,.66),h*rng.uniform(.51,.66)
    points=[]
    phases=[rng.uniform(0,6.283) for _ in range(2)]
    for angle in np.linspace(0,2*np.pi,36,endpoint=False):
        factor=1+.135*np.sin(3*angle+phases[0])+.075*np.cos(5*angle+phases[1])
        points.append((round(mid_x+radius_x*np.cos(angle)*factor),
                       round(mid_y+radius_y*np.sin(angle)*factor)))
    mask=Image.new("L",im.size)
    ImageDraw.Draw(mask).polygon(points,fill=255)
    return mask


def soft_mask(mask, strength=1.0):
    bounds=mask.getbbox()
    radius=max(1.2,min(7.0,min(bounds[2]-bounds[0],bounds[3]-bounds[1])*.073*strength))
    squeeze=2*max(1,round(radius*.85))+1
    return ImageChops.multiply(mask,mask.filter(ImageFilter.MinFilter(squeeze)).filter(ImageFilter.GaussianBlur(radius)))


def lowpass(signal, radius):
    """Pillow's F-mode filters are limited. Preserve signed float detail at 8-bit working precision."""
    array=np.uint8(np.clip(signal*255,0,255).round())
    blurred=Image.fromarray(array).filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(blurred,dtype=np.float32)/255


def brightness(rgb):
    return rgb@np.array([.23,.65,.12],dtype=np.float32)


def resample_interior(rgb,dx,dy):
    height,width=rgb.shape[:2]
    y,x=np.mgrid[:height,:width]
    x=np.clip(x+dx,0,width-1)
    y=np.clip(y+dy,0,height-1)
    a,b=x.astype(int),y.astype(int)
    aa,bb=np.minimum(a+1,width-1),np.minimum(b+1,height-1)
    fx,fy=(x-a)[...,None],(y-b)[...,None]
    return (1-fy)*((1-fx)*rgb[b,a]+fx*rgb[b,aa])+fy*((1-fx)*rgb[bb,a]+fx*rgb[bb,aa])


def material_guide(job,base,mask,donor):
    x,y,xx,yy=mask.getbbox()
    size=xx-x,yy-y
    source=np.asarray(base.crop((x,y,xx,yy)),dtype=np.float32)/255
    donor=np.asarray(donor.resize(size,Image.Resampling.LANCZOS),dtype=np.float32)/255
    gray=brightness(donor)
    short=min(size)
    if job.defect_type=="wet_stain":
        fine=lowpass(gray,max(1.6,short*.030))
        level=max(.12,np.quantile(fine,.79))
        darkness=np.clip((level-fine)/(level*.43),0,1)
        # Lightly compress faint texture and preserve the real, irregular moisture frontier.
        darkness=darkness**1.10
        amplitude=.21+.12*random.Random(job.seed).random()
        gain=1-amplitude*darkness[...,None]*np.array([.94,1.0,1.09])
        corrected=source*gain
    else:
        medium=lowpass(gray,max(1.45,short*.024))
        low=lowpass(gray,max(4.0,short*.128))
        relief=np.clip((medium-low)*1.62,-.28,.22)
        dy,dx=np.gradient(relief)
        dx=np.clip(dx*short*.48,-short*.072,short*.072)
        dy=np.clip(dy*short*.48,-short*.072,short*.072)
        warped=resample_interior(source,dx,dy)
        corrected=warped*(1+relief[...,None])+relief[...,None]*.32
    result=base.copy()
    alpha=soft_mask(mask.crop((x,y,xx,yy)),1.25)
    result.paste(Image.fromarray(np.uint8(np.clip(corrected*255,0,255).round())),(x,y),alpha)
    return result


def material_finish(job,generated,original,start,mask):
    a=np.asarray(original,dtype=np.float32)/255
    b=np.asarray(start,dtype=np.float32)/255
    c=np.asarray(generated,dtype=np.float32)/255
    a_l,b_l,c_l=brightness(a),brightness(b),brightness(c)
    # Fuse model variations of the local shading with the guide while retaining fine cardboard fibers
    # and the typography already in the source. Avoid transferring synthetic glyphs or foreign objects.
    ref=lowpass(b_l,1.5)-lowpass(a_l,1.5)
    ai=lowpass(c_l,1.85)-lowpass(a_l,1.85)
    if job.defect_type=="wet_stain":
        if job.mode=="transfer":
            moisture=np.clip(-ref,0,.32)
            influence=np.clip(moisture/.09,.12,1.0)
            predicted=np.clip(-ai,0,.30)
            absorb=(.81*moisture+.19*predicted*influence)
            gain=np.clip(absorb/(a_l+.09),0,.40)
            result=a*(1-gain[...,None]*np.array([.955,1,1.075]))
        else:
            adjustment=np.clip(ai,-.155,.075)
            result=a+adjustment[...,None]*.71
    else:
        if job.mode=="transfer":
            adjustment=np.clip(ai-ref,-.10,.10)
            result=b+adjustment[...,None]*.54
        else:
            adjustment=np.clip(ai,-.15,.125)
            result=a+adjustment[...,None]*.82
    return Image.fromarray(np.uint8(np.clip(result*255,0,255).round()))


def donor_guide(job,base,mask):
    donor=image_rgb(DATA/job.donor_file)
    donor=donor.crop(as_bounds(job.donor_crop,donor.size))
    rng=random.Random(job.geometry_seed)
    if job.defect_type!="crushed_corner" and rng.random()<.38:
        donor=ImageOps.mirror(donor)
    if job.preset=="guided_texture" and job.defect_type in ("dent","wet_stain"):
        return material_guide(job,base,mask,donor)
    x,y,xx,yy=mask.getbbox()
    width,height=xx-x,yy-y
    patch=ImageOps.fit(donor,(width,height),Image.Resampling.LANCZOS,centering=(.48,.49))
    rgb=np.asarray(patch,dtype=np.float32)/255
    bg=np.asarray(base.crop((x,y,xx,yy)),dtype=np.float32)/255
    if job.defect_type=="wet_stain":
        gray=rgb@np.array([.23,.65,.12],dtype=np.float32)
        white=max(.08,np.percentile(gray,76))
        multiplier=np.clip((gray/white)**.89,.45,1.0)
        rgb=bg*(.12+.88*multiplier[...,None])
    else:
        shift=np.percentile(bg,65,axis=(0,1))-np.percentile(rgb,66,axis=(0,1))
        rgb=np.clip(rgb+shift.clip(-.32,.32)*.80,0,1)
    alpha=soft_mask(mask.crop((x,y,xx,yy)),1.45)
    if job.defect_type=="crushed_corner":
        card=Image.new("L",base.size)
        pts=[(round(nx*base.width),round(ny*base.height)) for nx,ny in job.box_quad]
        ImageDraw.Draw(card).polygon(pts,fill=255)
        card=card.filter(ImageFilter.GaussianBlur(2.2))
        alpha=ImageChops.multiply(alpha,card.crop((x,y,xx,yy)))
    guide=base.copy()
    guide.paste(Image.fromarray(np.uint8(np.clip(rgb*255,0,255))),(x,y),alpha)
    return guide


def harmonize_border(decoded, original, window):
    mask=np.asarray(window,dtype=np.uint8)>0
    inner=np.asarray(window.filter(ImageFilter.MinFilter(11)),dtype=np.uint8)>0
    rim=mask & ~inner
    x=np.asarray(decoded,dtype=np.float32)
    y=np.asarray(original,dtype=np.float32)
    if rim.sum()>35:
        offset=np.median(y[rim]-x[rim],axis=0)
        x=np.clip(x+.76*np.clip(offset,-28,28),0,255)
    return Image.fromarray(x.round().astype(np.uint8))


@torch.inference_mode()
def render_guided(job,pipe,revision,model,output_folder=CANDIDATES,recipe=None):
    base=image_rgb(DATA/job.base_file)
    if recipe:
        with Image.open(ROOT/"data"/"synthetic"/"sdxl"/recipe["mask"]) as f:
            mask=f.convert("L")
    else:
        trace=Job(job.name,job.defect_type,job.base_file,job.source,job.box_quad,job.geometry_seed,
                  job.preset,job.prompt_variant,job.corner,job.wave)
        mask=variant_mask(job,base) if job.mode=="variant" else make_mask(trace,base.size)
    bounds=mask.getbbox()
    crop=tuple(json.loads(recipe["crop"])) if recipe else square_crop(bounds,base.size,zoom=2.36)
    source=base.crop(crop)
    start=(donor_guide(job,base,mask).crop(crop) if job.mode=="transfer" else source)
    focus=window=mask.crop(crop)
    setting={"guided":(576,16,5.2),"guided_detail":(640,18,5.3),"guided_quick":(512,14,5.0),"guided_texture":(512,14,4.8)}[job.preset]
    if model!=MODEL:
        setting=(min(512,setting[0]),setting[1],setting[2])
    size,steps,guidance=setting
    strength=MODE_STRENGTH[job.mode][job.defect_type]
    strength += (-.018,0,.025)[job.prompt_variant]
    if job.preset=="guided_texture":
        strength-=.045 if job.mode=="transfer" else .035
    prompt=PROMPTS[job.defect_type]+" Documentary close-up of the same damaged shipping box, worn cardboard grain, same camera perspective and ambient light."
    negative=NEGATIVE+", giant damage, new box, product advertising, clean surface, plastic wrap"
    if recipe:
        size,steps,guidance,strength=int(recipe["size"]),int(recipe["steps"]),float(recipe["guidance"]),float(recipe["strength"])
        prompt,negative=recipe["prompt"],recipe["negative_prompt"]
    generated=pipe(
        prompt=prompt,negative_prompt=negative,image=start.resize((size,size),Image.Resampling.LANCZOS),
        mask_image=focus.resize((size,size),Image.Resampling.NEAREST),height=size,width=size,
        num_inference_steps=steps,guidance_scale=guidance,strength=strength,
        generator=torch.Generator(device="cuda").manual_seed(job.seed),
    ).images[0].resize(start.size,Image.Resampling.LANCZOS)
    corrected=harmonize_border(generated,source,window)
    if job.preset=="guided_texture" and job.defect_type in ("dent","wet_stain"):
        corrected=material_finish(job,corrected,source,start,window)
    alpha=soft_mask(window)
    composite=Image.composite(corrected,source,alpha)
    final=base.copy()
    final.paste(composite,crop[:2])
    original_pixels=np.asarray(source,dtype=np.int16)
    mask_pixels=np.asarray(window)>0
    delta=np.abs(np.asarray(composite,dtype=np.int16)-original_pixels)[mask_pixels].mean()
    guided_delta=np.abs(np.asarray(composite,dtype=np.int16)-np.asarray(start,dtype=np.int16))[mask_pixels].mean()
    output_folder.mkdir(parents=True,exist_ok=True)
    final.save(output_folder/f"{job.name}.png",compress_level=3)
    mask.save(output_folder/f"{job.name}_mask.png")
    row=dict(**asdict(job),model=model,model_revision=revision,prompt=prompt,negative_prompt=negative,
             resolution=size,steps=steps,guidance=guidance,strength=strength,crop=crop,mask_bounds=bounds,
             masked_mean_abs_rgb_delta=round(float(delta),3), masked_delta_from_guide=round(float(guided_delta),3),
             method="reference_guided_diffusion_"+job.mode)
    (output_folder/f"{job.name}.json").write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf8")
    return float(delta),float(guided_delta)


def generate_guided(jobs,model):
    queue=[job for job in jobs if not (CANDIDATES/f"{job.name}.json").exists()]
    if not queue:
        print("Requested candidates already generated.",flush=True)
        return
    pipe,revision=get_pipeline(model)
    for k,job in enumerate(queue,1):
        start=time.perf_counter()
        delta,changed=render_guided(job,pipe,revision,model)
        print(f"{k:3}/{len(queue)} {job.name} {job.mode:8} {job.defect_type:14} "
              f"change={delta:5.1f} guide={changed:5.1f} {time.perf_counter()-start:4.1f}s",flush=True)


if __name__=="__main__":
    from inpaint import FALLBACK
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave",type=int,required=True)
    parser.add_argument("--count",type=int,required=True)
    parser.add_argument("--types",nargs="+",choices=TYPES,default=TYPES)
    parser.add_argument("--preset",choices=("guided","guided_detail","guided_quick","guided_texture"),default="guided")
    parser.add_argument("--mode",choices=("mix","transfer","variant"),default="mix")
    parser.add_argument("--model",choices=("sdxl","sd15"),default="sdxl")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    model=MODEL if args.model=="sdxl" else FALLBACK
    jobs=plan_jobs(args.wave,args.count,args.types,args.preset,args.mode,args.model,args.pilot)
    jobs=sorted(jobs,key=lambda job:(int(job.name.rsplit("_",1)[1]),TYPES.index(job.defect_type)))
    generate_guided(jobs,model)

