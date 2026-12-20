"""Localized Stable Diffusion XL inpainting for synthetic parcel damage."""
import argparse
import csv
from dataclasses import asdict, dataclass
import json
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
import torch

from classifier import DATA, ROOT, TYPES, image_rgb, read_csv

MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
REVISION = "115134f363124c53c7d878647567d04daf26e41e"
FALLBACK = "stable-diffusion-v1-5/stable-diffusion-inpainting"
FALLBACK_REVISION = "8a4288a"
CACHE = ROOT.parent / ".dssc5113-model-cache"
CANDIDATES = ROOT / "review" / "candidates"
FACES = ROOT / "data" / "annotations" / "faces.csv"
FIXED_PREFIX = "An unretouched photograph of the same brown corrugated cardboard shipping box. "
FIXED_SUFFIX = " Match the existing camera angle, material, cardboard grain, exposure and scene lighting."
NEGATIVE = "CGI, illustration, sticker, added writing, new barcode, extra object, duplicate box, different background, blur, low detail, glowing edges, rectangular patch, packing foam"
DESCRIPTION = {
    "dent": (
        "A distinct inward dent in the flat cardboard panel, the paper buckled in a shallow concave depression with diagonal compression creases.",
        "A broad inward impact dimple in the panel of the parcel, bent corrugated fibers and two small shadowed compression creases in the cardboard.",
        "The center of the carton panel is visibly pushed inward, with a soft inward fold and sharp paper stress wrinkles around it.",
    ),
    "tear": (
        "A short jagged rip in the cardboard panel, torn brown paper fibers curl slightly out, a dark narrow gap and exposed corrugated layers.",
        "An irregular puncture tearing the kraft paper, slit edges split and curl showing the dark parcel interior and a few frayed cardboard fibers.",
        "A short ripped-open split in the kraft cardboard with one uneven thin flap of broken cardboard and a narrow dark opening.",
    ),
    "wet_stain": (
        "An irregular darker brown water stain soaked into the matte cardboard surface, feathered wavy tide line, subtle darker damp fibers, the carton shape stays intact.",
        "A visible patch of water-soaked brown cardboard, blotchy darker wet paper and its uneven drying boundary, no pooled liquid, same intact box surface.",
        "One asymmetrical dark damp patch in the lower cardboard face with a realistic mottled water tide mark and visible paper texture across it.",
    ),
    "crushed_corner": (
        "The outer corner of the same box is crushed inward and flattened, misshapen corner silhouette with short accordion creases in the corrugated cardboard.",
        "A caved-in corner of the parcel with a compressed roundish corner and folded cardboard ridges along both adjacent edges.",
        "A bent and collapsed box corner, pushed inwards from impact, with intersecting sharp buckling wrinkles and compressed kraft fibers.",
    ),
}
TYPE_CODE = {"dent": "de", "tear": "te", "wet_stain": "we", "crushed_corner": "cr"}
PRESETS = {
    "detailed": {"size": 768, "steps": 20, "guidance": 6.2},
    "standard": {"size": 640, "steps": 16, "guidance": 6.0},
    "quick": {"size": 576, "steps": 12, "guidance": 5.7},
}
STRENGTH = {"dent": .87, "tear": .95, "wet_stain": .81, "crushed_corner": .96}


@dataclass(frozen=True)
class Job:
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


def site_data():
    source_map = {r["file"]: r for r in read_csv(DATA/"manifest.csv")}
    sites = {}
    for row in read_csv(FACES):
        path = row["base_file"]
        info = source_map[path]
        if (info["split"],info["label"]) != ("train","intact"):
            raise ValueError(f"Incorrect source for synthesis {path}")
        quad = tuple((float(row[f"x{i}"]),float(row[f"y{i}"])) for i in range(4))
        sites[int(Path(path).stem.split("_")[1])] = (path,row["source"],quad,info["group_id"])
    return sites


def choose_jobs(stage, wave, defects, samples, preset):
    sites = site_data()
    if stage == "pilot":
        fixed = {
            "dent":             (23,39,50,60,70,93),
            "tear":             (14,21,42,59,77,95),
            "wet_stain":        (12,25,40,48,62,85),
            "crushed_corner":   (7,23,36,51,66,94),
        }
    for defect in defects:
        code = TYPE_CODE[defect]
        rng = random.Random(731291+wave*1003+TYPES.index(defect)*1000003)
        if stage == "pilot":
            picked = list(fixed[defect])
        else:
            all_by_source = {
                source: rng.sample(keys,len(keys))
                for source in ("nb","bc")
                if (keys := [i for i,site in sites.items() if site[1]==source])
            }
            # Preserve visual variety across both source collections.
            picked = []
            for n in range(samples):
                source = "bc" if n%10 in (2,5,8) else "nb"
                pool = all_by_source[source]
                picked.append(pool.pop() if pool else rng.choice([i for i,v in sites.items() if v[1]==source]))
        for n,index in enumerate(picked):
            path,source,quad,_ = sites[index]
            ident = f"{'p' if stage=='pilot' else 'w'}{wave:02}_{code}_{n+1:03}"
            mode = ("detailed" if n%2==0 else "standard") if stage=="pilot" and preset=="auto" else preset
            if mode=="auto":
                mode="standard"
            # Site/seed are independent of classifier seeds and validation.
            yield Job(ident,defect,path,source,quad,rng.randrange(2**32),mode,n%3,
                      rng.randrange(4),wave)


def project_quad(quad, u, v, size):
    a,b,c,d = quad
    weights = ((1-u)*(1-v),u*(1-v),u*v,(1-u)*v)
    return tuple(round(sum(p[coord]*w for p,w in zip((a,b,c,d),weights))*size[coord]) for coord in (0,1))


def make_mask(job, size):
    rng = random.Random(job.seed)
    defect = job.defect_type
    if defect == "crushed_corner":
        u,v = ((.05,.05),(.95,.06),(.95,.95),(.05,.95))[job.corner]
        ru,rv = rng.uniform(.24,.32),rng.uniform(.21,.29)
        allow_exterior = True
    elif defect == "wet_stain":
        u,v = rng.uniform(.28,.70),rng.uniform(.58,.79)
        ru,rv = rng.uniform(.18,.27),rng.uniform(.18,.23)
        allow_exterior = False
    elif defect == "tear":
        u,v = rng.uniform(.33,.67),rng.uniform(.32,.68)
        ru,rv = rng.uniform(.21,.30),rng.uniform(.15,.22)
        allow_exterior = False
    else:
        u,v = rng.uniform(.31,.67),rng.uniform(.34,.64)
        ru,rv = rng.uniform(.24,.33),rng.uniform(.20,.28)
        allow_exterior = False
    angle = rng.uniform(-.55,.55)
    phase = rng.uniform(0, 2*pi)
    points = []
    for i in range(30):
        theta = 2*pi*i/30
        irregular = 1 + .11*sin(3*theta+phase) + .06*cos(5*theta-phase)
        dx,dy = ru*cos(theta)*irregular,rv*sin(theta)*irregular
        points.append(project_quad(job.box_quad,u + dx*cos(angle)-dy*sin(angle),v + dx*sin(angle)+dy*cos(angle),size))
    mask = Image.new("L",size)
    ImageDraw.Draw(mask).polygon(points,fill=255)
    if not allow_exterior:
        face = Image.new("L",size)
        ImageDraw.Draw(face).polygon([project_quad(job.box_quad,*p,size) for p in ((.025,.025),(.975,.025),(.975,.975),(.025,.975))],fill=255)
        mask = ImageChops.multiply(mask,face)
    if not mask.getbbox():
        raise ValueError(f"{job.name} mask is empty")
    return mask


def square_crop(bounds, size, zoom=2.55):
    left,top,right,bottom = bounds
    side = min(*size, max(round(max(right-left,bottom-top)*zoom),round(min(size)*.28)))
    x = max(0,min(size[0]-side,(left+right-side)//2))
    y = max(0,min(size[1]-side,(top+bottom-side)//2))
    return x,y,x+side,y+side


def get_pipeline(model=MODEL):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this local generation configuration.")
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLInpaintPipeline, StableDiffusionInpaintPipeline
    from huggingface_hub import snapshot_download
    if model not in (MODEL,FALLBACK):
        raise ValueError(f"Unknown checkpoint {model}")
    revision = REVISION if model==MODEL else FALLBACK_REVISION
    local_alt = CACHE/"sdxl-inpaint"
    weights = "unet/diffusion_pytorch_model.fp16.safetensors"
    config = dict(torch_dtype=torch.float16,variant="fp16",use_safetensors=True,local_files_only=True)
    if model==MODEL and (local_alt/weights).is_file():
        checkpoint = local_alt
        resolved_revision = REVISION
    else:
        checkpoint = Path(snapshot_download(model,revision=revision,cache_dir=str(CACHE),local_files_only=True))
        resolved_revision = checkpoint.name
    if not (checkpoint/weights).is_file():
        raise FileNotFoundError(f"The checkpoint download is incomplete at {checkpoint}.")
    if model==MODEL:
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(checkpoint,add_watermarker=False,**config)
    else:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(checkpoint,**config)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.to(memory_format=torch.channels_last)
    if torch.cuda.mem_get_info()[0] < 9.5*1024**3:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe,resolved_revision


def render(job, pipe, revision, output_folder=CANDIDATES, model=MODEL, recipe=None):
    base = image_rgb(DATA / job.base_file)
    if recipe:
        with Image.open(ROOT/"data"/"synthetic"/"sdxl"/recipe["mask"]) as saved_mask:
            mask = saved_mask.convert("L")
    else:
        mask = make_mask(job,base.size)
    bounds = mask.getbbox()
    crop = tuple(json.loads(recipe["crop"])) if recipe else square_crop(bounds,base.size)
    patch = base.crop(crop)
    window = mask.crop(crop)
    label = job.defect_type
    preset = PRESETS[job.preset]
    size = preset["size"] if model==MODEL else {"detailed":640,"standard":512,"quick":512}[job.preset]
    prompt = FIXED_PREFIX + DESCRIPTION[label][job.prompt_variant] + FIXED_SUFFIX
    negative = NEGATIVE
    if label in ("dent","crushed_corner"):
        negative += ", holes through the cardboard, liquid, stain"
    if label == "wet_stain":
        negative += ", torn cardboard, puddle, water droplets, black paint, mold, teal stain"
    strength = STRENGTH[label]
    if recipe:
        size, strength = int(recipe["size"]), float(recipe["strength"])
        preset = {"steps":int(recipe["steps"]), "guidance":float(recipe["guidance"])}
        prompt, negative = recipe["prompt"], recipe["negative_prompt"]
    result = pipe(
        prompt=prompt,negative_prompt=negative,image=patch.resize((size,size),Image.Resampling.LANCZOS),
        mask_image=window.resize((size,size),Image.Resampling.NEAREST),height=size,width=size,
        num_inference_steps=preset["steps"],guidance_scale=preset["guidance"],strength=strength,
        generator=torch.Generator(device="cuda").manual_seed(job.seed),
    ).images[0].resize(patch.size,Image.Resampling.LANCZOS)
    feather = max(1.35,min(5.4,(bounds[2]-bounds[0]+bounds[3]-bounds[1])*.017))
    alpha = ImageChops.multiply(window,window.filter(ImageFilter.GaussianBlur(feather)))
    composed = Image.composite(result,patch,alpha)
    final = base.copy()
    final.paste(composed,crop[:2])
    delta = np.abs(np.asarray(composed,dtype=np.int16)-np.asarray(patch,dtype=np.int16))
    selected = np.asarray(window)>0
    change = float(delta[selected].mean())
    output_folder.mkdir(parents=True,exist_ok=True)
    final.save(output_folder/f"{job.name}.png",compress_level=3)
    mask.save(output_folder/f"{job.name}_mask.png")
    row = dict(**asdict(job), model=model, model_revision=revision,prompt=prompt,
               negative_prompt=negative,resolution=size,steps=preset["steps"],guidance=preset["guidance"],
               strength=strength,crop=crop,mask_bounds=bounds,masked_mean_abs_rgb_delta=round(change,3),
               method="diffusion_inpainting")
    (output_folder/f"{job.name}.json").write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf-8")
    return change


def generate(jobs, model=MODEL):
    todo = [job for job in jobs if not (CANDIDATES/f"{job.name}.json").is_file()]
    if not todo:
        print("Requested candidates already exist.",flush=True)
        return
    pipe, revision = get_pipeline(model)
    for i,job in enumerate(todo,1):
        start = time.perf_counter()
        change = render(job,pipe,revision,model=model)
        elapsed = time.perf_counter()-start
        print(f"{i:3}/{len(todo)} {job.name} {job.defect_type:14} delta={change:5.1f} {elapsed:5.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("pilot","pool"),required=True)
    parser.add_argument("--wave",type=int,default=0)
    parser.add_argument("--samples",type=int,default=45,help="Candidate count per defect for a pool wave")
    parser.add_argument("--preset",choices=("auto",*PRESETS),default="auto")
    parser.add_argument("--types",nargs="+",choices=TYPES,default=TYPES)
    parser.add_argument("--model",choices=("sdxl","sd15"),default="sdxl")
    args=parser.parse_args()
    model = MODEL if args.model=="sdxl" else FALLBACK
    generate(choose_jobs(args.stage,args.wave,args.types,args.samples,args.preset),model)

