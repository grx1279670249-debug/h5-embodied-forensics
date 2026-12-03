"""Score frozen predictions on the two previously blinded, reframed steel-bar cases."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[1] / 'blind_pair_nov28_v1' / 'reframed'
MODELS = ('yolo', 'gemini')
NAMES = {'yolo':'YOLO + image matching', 'gemini':'Gemini 2.0 Flash'}
CASES = ('K','M')
DARK, GREEN, RED, AMBER = '#213239', '#00b88f', '#e84335', '#e8a319'
ACTIVE = {'visible','uncertain','not_visible'}
SHAPES = {'straight','bent','unresolved'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/' + name, size)


def mark(image, reference, point, uncertain):
    out = image.copy()
    d = ImageDraw.Draw(out)
    r = 10
    if point is not None and reference is not None and math.dist(reference,point)>2*r:
        line = tuple(reference)+tuple(point)
        d.line(line, fill='white', width=4)
        d.line(line, fill=DARK, width=1)
    if reference is not None:
        x,y=reference
        d.ellipse((x-r,y-r,x+r,y+r), outline=DARK, width=5)
        d.ellipse((x-r+1,y-r+1,x+r-1,y+r-1), outline=GREEN, width=3)
    if point is not None:
        x,y=point
        for width,color in [(6,DARK),(3,AMBER if uncertain else RED)]:
            d.line((x-6,y-6,x+6,y+6),fill=color,width=width)
            d.line((x+6,y-6,x-6,y+6),fill=color,width=width)
    return out


def draw_case(case, first, side, key, components, scores):
    w,h=first.size
    border=14
    top=56
    bottom=98
    canvas=Image.new('RGB',(len(components)*(w+border)+w+2*border,top+h+bottom),'#faf9f5')
    d=ImageDraw.Draw(canvas)
    d.text((border,13),f'Case {case}   |   First view with P',font=font(23,True),fill=DARK)
    canvas.paste(first,(border,top))
    d.text((border, top+h+10),'Revealed shape: '+key['shape'],font=font(21,True),fill=DARK)
    d.text((border, top+h+42),'Ring = geometry P     Cross = submitted point',font=font(18),fill=DARK)
    d.text((border, top+h+67),'Orange cross = uncertain estimate',font=font(16),fill='#694400')
    for idx,model in enumerate(components,1):
        x=border+(w+border)*idx
        d.text((x,13),NAMES[model],font=font(23,True),fill=DARK)
        sc=scores[model]
        annotated=mark(side,key['point_px'] if key['visible'] else None,
                       sc['reader_point_px'],sc['visibility_answer']=='uncertain')
        canvas.paste(annotated,(x,top))
        loc = sc['independent_location_score'].replace('_',' ')
        err = sc['point_distance_px']
        point_info='no point submitted' if err is None else f'error {err:.1f} px'
        d.text((x,top+h+10),f'P: {loc}   |   {point_info}',font=font(19,True),fill=DARK)
        d.text((x,top+h+43),f"Shape: {sc['shape_answer']}   |   {sc['shape_score']}",font=font(20),fill=DARK)
    return canvas


def evaluate(yolo, gemini, out):
    out.mkdir(exist_ok=True, parents=True)
    envelope=FIXTURE/'private'/'answer_envelope.json'
    keyfile=FIXTURE/'results'/'key.json'
    keys=read(keyfile)
    assert keys['source_commitment']==sha(envelope)
    truth_digests=read(envelope)['file_sha256']
    masks_base=FIXTURE/'private'
    assert sha(masks_base/'truth.json')==truth_digests['truth.json']
    original=read(masks_base/'truth.json')
    manifest=read(FIXTURE/'public'/'manifest.json')
    grade=runpy.run_path(str(FIXTURE/'protocol'/'score_and_plot.py'))['grade']
    paths={'yolo':yolo,'gemini':gemini}
    docs={m:read(p) for m,p in paths.items() if p is not None}
    for m,doc in docs.items():
        if set(doc['cases'])!=set(CASES):
            raise ValueError(f'Expected exactly K and M for {m}')
    report={'fixture':str(FIXTURE), 'commitment_sha256':sha(envelope),
            'policy':'Original frozen grade function. Same visible target segment (one pixel boundary tolerance) and P error <= one local diameter (at least 4 px). Shape scored separately.',
            'models':{m:({'status':'RUN','answer_file':str(paths[m]),'answer_sha256':sha(paths[m])} if m in docs else {'status':'NOT RUN','answer_file':None,'answer_sha256':None}) for m in MODELS},
            'cases':{}}
    rows=[]
    for case in CASES:
        key=keys['cases'][case]
        geom=original[case]
        assert key['shape']==('bent' if geom['is_bent'] else 'straight')
        assert key['point_px']==geom['views']['side']['anchor_px']
        assert key['diameter_px']==geom['views']['side']['local_diameter_px']
        first_rel=f'public/{case}/first_marked.png'
        side_rel=f'public/{case}/side.png'
        for path in (first_rel,side_rel):
            assert sha(FIXTURE/path)==manifest['public_files_sha256'][path]
        assert sha(FIXTURE/key['mask_path'])==truth_digests[f'{case}/side_segment.png']
        with Image.open(FIXTURE/first_rel) as raw: first=raw.convert('RGB')
        with Image.open(FIXTURE/side_rel) as raw: side=raw.convert('RGB')
        with Image.open(FIXTURE/key['mask_path']) as raw: mask=raw.convert('L')
        assert first.size==side.size==mask.size==(840,672)
        scores={m:None for m in MODELS}
        for m,doc in docs.items():
            a=doc['cases'][case]
            if a['shape'] not in SHAPES or a['visibility'] not in ACTIVE:
                raise ValueError(f'Invalid categorical value for {m}/{case}')
            if a['visibility']=='not_visible' and a['point'] is not None:
                raise ValueError(f'Point submitted although explicitly not visible in {m}/{case}')
            scores[m]=grade(a,key,mask,True)
        report['cases'][case]={'geometric_p_px':key['point_px'],'shape':key['shape'],'diameter_px':key['diameter_px'],'scores':scores}
        row=draw_case(case,first,side,key,list(docs),scores)
        row.save(out/f'case_{case}.jpg', quality=94,subsampling=0)
        rows.append(row)
    for m in docs:
        sc=[report['cases'][c]['scores'][m] for c in CASES]
        report['models'][m].update({'total_cases':len(sc),
            'found_p':sum(a['exact_point_found'] is True for a in sc),
            'shape_correct':sum(a['shape_score']=='correct' for a in sc),
            'shape_unresolved':sum(a['shape_score']=='unresolved' for a in sc),
            'joint_found_and_correct':sum(a['joint_exact_location_and_shape'] is True for a in sc)})
    missing=[NAMES[m] for m in MODELS if m not in docs]
    sw=1450 if len(docs)<2 else 1920
    for i,row in enumerate(rows):
        sw=min(sw,row.width)
        rows[i]=row.resize((sw,round(sw*row.height/row.width)),Image.Resampling.LANCZOS)
    foot=53 if missing else 12
    overview=Image.new('RGB',(sw,sum(r.height for r in rows)+foot),'#faf9f5')
    y=0
    for row in rows: overview.paste(row,(0,y));y+=row.height
    if missing:
        ImageDraw.Draw(overview).text((12,y+8),'NOT RUN: '+', '.join(missing),font=font(21,True),fill=DARK)
    overview.save(out/'comparison.jpg',quality=93,subsampling=0)
    (out/'score.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--yolo',type=Path)
    parser.add_argument('--gemini',type=Path)
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    if args.yolo is None and args.gemini is None:
        parser.error('Supply at least one completed reader result.')
    evaluate(args.yolo,args.gemini,args.out)
