"""Score submitted points in the native side-image coordinate system after unblinding."""
import argparse
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

CASES = ('K', 'M')
CONDITIONS = ('search', 'given')
INK = '#183634'
MUTED = '#435b59'
GROUND = '#faf9f5'
TRUTH = '#18caa1'
PRED = '#ed5148'
MAYBE = '#f3ad32'
DARK = '#152421'
FONT_FALLBACK = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def grade(answer, key, mask, is_unaided):
    width, height = mask.size
    visibility, shape = answer['visibility'], answer['shape']
    if visibility not in ('visible', 'uncertain', 'not_visible'):
        raise ValueError('Unexpected reader visibility')
    if shape not in ('bent', 'straight', 'unresolved') or key['shape'] not in ('bent', 'straight'):
        raise ValueError('Unexpected shape label')
    radius = max(4.0, float(key['diameter_px']))
    px = None
    if answer['point'] is not None:
        x, y = answer['point']
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1000 for v in (x, y)):
            raise ValueError('Reader point must be within [0, 1000] on each axis')
        px = [x*width/1000, y*height/1000]

    reference = key.get('point_px')
    error = None if px is None or reference is None else math.dist(px, reference)
    hit = None
    if px is not None:
        ix = min(width-1, int(math.floor(px[0]+0.5)))
        iy = min(height-1, int(math.floor(px[1]+0.5)))
        hit = any(mask.getpixel((ix+dx, iy+dy)) > 0
                  for dx, dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1))
                  if 0 <= ix+dx < width and 0 <= iy+dy < height)

    location = 'provided'
    precise = None
    if is_unaided:
        if not key['visible']:
            location = 'correctly_withheld' if px is None and visibility != 'visible' else 'occluded_point_claimed'
        elif visibility == 'visible' and error is not None and hit and error <= radius:
            location, precise = 'found', True
        else:
            precise = False
            if visibility != 'visible' or px is None:
                location = 'unresolved'
            elif not hit:
                location = 'wrong_surface'
            else:
                location = 'outside_tolerance'

    shape_score = 'unresolved' if shape == 'unresolved' else ('correct' if shape == key['shape'] else 'incorrect')
    return {
        'visibility_answer': visibility, 'shape_answer': shape, 'shape_score': shape_score,
        'input_point_0_1000': answer['point'], 'reader_point_px': px,
        'reason': answer.get('reason', ''),
        'point_distance_px': None if error is None else round(error, 3),
        'on_visible_target_with_1px_tolerance': hit, 'point_tolerance_px': round(radius, 3),
        'independent_location_score': location, 'exact_point_found': precise,
        'joint_exact_location_and_shape': bool(precise and shape_score=='correct') if is_unaided and key['visible'] else None
    }


COPY = '#74a5cf'


def draw_copy(d, point, radius):
    x,y=point
    loop=[(x,y-radius),(x+radius,y),(x,y+radius),(x-radius,y),(x,y-radius)]
    d.line(loop, fill=DARK, width=5)
    d.line(loop, fill=COPY, width=3)


def draw_marks(im, ref, pred, uncertain, visible, zoom=1.0, copy=None):
    """Coordinates already expressed in the destination; symbols stay legible at either scale."""
    d = ImageDraw.Draw(im)
    rad = max(7, round(im.width*.013) if zoom == 1 else 9)
    cross = max(4, int(rad*.67))
    if copy is not None:
        draw_copy(d, copy, rad+4)
    if ref is not None and pred is not None and math.dist(ref,pred) > rad:
        d.line((tuple(ref),tuple(pred)), fill='#ffffff', width=3)
        d.line((tuple(ref),tuple(pred)), fill=DARK, width=1)
    if ref is not None:
        x,y=ref
        box=(x-rad,y-rad,x+rad,y+rad)
        if visible:
            d.ellipse(box,outline=DARK,width=max(4,rad//2))
            d.ellipse((x-rad+1,y-rad+1,x+rad-1,y+rad-1),outline=TRUTH,width=max(2,rad//3))
        else:
            for i in range(0,360,55):
                d.arc(box, start=i,end=i+28,fill=TRUTH,width=3)
    if pred is not None:
        x,y=pred
        color=MAYBE if uncertain else PRED
        for width,fill in [(5,DARK),(3,color)]:
            d.line((x-cross,y-cross,x+cross,y+cross),fill=fill,width=width)
            d.line((x-cross,y+cross,x+cross,y-cross),fill=fill,width=width)


def run(root):
    source=root/'protocol'/'fonts'/'NotoSansCJKsc-Regular.otf'
    using_zh=source.is_file()
    fontpath=str(source) if using_zh else FONT_FALLBACK
    shape_names={'bent':('弯曲','bent'),'straight':('直','straight'),'unresolved':('未定','unresolved')}
    state_names={
      'found':('找回 P','P found'),'unresolved':('位置未定','location unresolved'),
      'outside_tolerance':('同根，超过点位容差','same shaft, outside P tolerance'),
      'wrong_surface':('未指中目标筋','missed target shaft'),
      'correctly_withheld':('遮挡，未硬配','occluded; withheld'),
      'occluded_point_claimed':('遮挡时给点','location claimed while occluded'),
      'provided':('位置已给','location supplied')}
    def T(zh,en): return zh if using_zh else en
    def choose(table,key):return T(*table[key])
    keydoc=load_json(root/'results'/'key.json')['cases']
    answerdocs={cond:load_json(root/'answers'/f'{cond}.json') for cond in CONDITIONS}
    out=root/'results'
    out.mkdir(exist_ok=True)
    scores={'units':'native side-image pixels',
            'coordinates':'upper-left origin; normalized [x,y] multiplied by (W,H)/1000 per the visible coordinate rulers; mask lookup clipped at the outermost pixel',
            'metric':'visible target shaft within 1px, plus max(4px, local projected bar diameter) distance, and declared visible; supplied-location condition not scored for tracking',
            'copy_first_baseline':'Reuse the normalized first-view P in the side image. within_tolerance is a distance-only comparison, without a bar-mask hit or visibility claim.',
            'cases':{}}
    rows=[]
    for case in CASES:
        first=Image.open(root/'public'/case/'first_marked.png').convert('RGB')
        side=Image.open(root/'public'/case/'side.png').convert('RGB')
        key=keydoc[case]
        mask=Image.open(root/key['mask_path']).convert('L')
        if mask.size != side.size:raise ValueError('Target mask and rendered view dimensions differ')
        w,h=side.size
        entries={c:grade(answerdocs[c]['cases'][case],key,mask,c=='search') for c in CONDITIONS}
        first_x,first_y=key['first_point_px']
        copy=[first_x*w/first.width,first_y*h/first.height]
        ref=key.get('point_px')
        copy_distance=None if ref is None else math.dist(copy,ref)
        copy_threshold=max(4.0,float(key['diameter_px']))
        if copy_distance is None:
            within=None
        else:
            within=copy_distance<=copy_threshold
        scores['cases'][case]={'first_point_px':key['first_point_px'], 'copy_first_point_px':copy,
               'copy_first_distance_px':None if copy_distance is None else round(copy_distance,3),
               'copy_first_within_tolerance':within,
               'width':w,'height':h,'truth_shape':key['shape'],'true_point_visible':key['visible'],
               'truth_point_px':key['point_px'],'local_diameter_px':key['diameter_px'],'conditions':entries}
        pad,gap=max(10,w//42),max(7,w//70)
        line1=max(37,w//15)
        subtitle=max(31,w//19)
        bottom=max(108,w//6); inset=bottom-2*gap
        header=line1+subtitle+gap
        page=Image.new('RGB',(2*pad+3*w+2*gap,header+h+bottom+pad),GROUND)
        d=ImageDraw.Draw(page)
        def F(size):return ImageFont.truetype(fontpath,max(14,round(size)))
        fhead=F(w*.041); ftxt=F(w*.031); fsmall=F(w*.027)
        d.text((pad,3),T('样例 ','Case ')+case+T('   ·   目标筋真值：','   /   True target shape: ')+choose(shape_names,key['shape']),font=fhead,fill=INK)
        titles=[T('首图指定 P','P marked in first image'),T('侧面  ·  自己找回 P','Side view  /  find P'),T('侧面  ·  告知 P 的位置','Side view  /  P supplied')]
        for j,title in enumerate(titles):
            x0=pad+j*(w+gap)
            d.text((x0,line1+1),title,font=ftxt,fill=INK)
        page.paste(first,(pad,header))
        base=header+h+gap
        legend_x=pad+19
        for n,(marker,label) in enumerate([('circle',T('揭盲后的几何点 P','Geometry P after reveal')),('cross',T('读者标点','Reader point')),('estimate',T('读者不确定时的估计点','Reader tentative point')),('copy',T('首图同位置  /  copy','Copy first-view coordinate'))]):
            yy=base+round((n+.46)*((bottom-2*gap)/4))
            if marker=='copy':draw_copy(d,(legend_x,yy),9)
            elif marker=='circle':d.ellipse((legend_x-8,yy-8,legend_x+8,yy+8),outline=TRUTH,width=4)
            else:
                color=PRED if marker=='cross' else MAYBE
                d.line((legend_x-6,yy-6,legend_x+6,yy+6),fill=color,width=3)
                d.line((legend_x-6,yy+6,legend_x+6,yy-6),fill=color,width=3)
            d.text((legend_x+18,yy),label,font=fsmall,fill=MUTED,anchor='lm')
        for j,cond in enumerate(CONDITIONS,1):
            e=entries[cond]; x0=pad+j*(w+gap)
            px=e['reader_point_px']; ref=key['point_px']; uncertain=e['visibility_answer']!='visible'
            im=side.copy()
            baseline=copy if cond=='search' else None
            draw_marks(im,ref,px,uncertain,key['visible'],copy=baseline)
            page.paste(im,(x0,header))
            # Magnify the prediction; if no point was returned, center the crop on the geometric reference.
            focal=px or ref
            if focal is not None:
                half=max(12,round(w*.026))
                cx,cy=[round(k) for k in focal]
                box=(cx-half,cy-half,cx+half,cy+half)
                detail=side.crop(box).resize((inset,inset),Image.Resampling.LANCZOS)
                conv=lambda p: None if p is None else [(p[0]-box[0])*inset/(2*half),(p[1]-box[1])*inset/(2*half)]
                draw_marks(detail,conv(ref),conv(px),uncertain,key['visible'],zoom=2.0,copy=conv(baseline))
                page.paste(detail,(x0,base))
            tx=x0+inset+gap
            name=choose(shape_names,e['shape_answer'])
            shape_status=T('相符','matches') if e['shape_score']=='correct' else (T('不符','incorrect') if e['shape_score']=='incorrect' else T('保留未定','withheld'))
            line=T('读出：','Read: ')+name+'  /  '+shape_status
            d.text((tx,base),line,font=ftxt,fill=INK)
            d.text((tx,base+inset*.37),choose(state_names,e['independent_location_score']),font=fsmall,fill=MUTED)
            if e['point_distance_px'] is not None:
                dist=f"{e['point_distance_px']:.1f} px"
                desc=T('距 P ','From P: ')+dist
            else:
                desc=T('读者未标点','No reader point')
            d.text((tx,base+inset*.69),desc,font=fsmall,fill=MUTED)
        fn=out/f'{case}_指认.png'
        page.save(fn)
        rows.append(page)
    info=out/'score.json'
    info.write_text(json.dumps(scores,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    ww=max(p.width for p in rows); yy=0; strip=Image.new('RGB',(ww,sum(p.height for p in rows)+10),GROUND)
    for page in rows:
        strip.paste(page,(0,yy)); yy+=page.height+10
    if strip.width>1850:
        strip=strip.resize((1850,round(strip.height*1850/strip.width)),Image.Resampling.LANCZOS)
    strip.save(out/'盲测指认.jpg',quality=95,subsampling=0)
    print(f"Scored {len(scores['cases'])} anonymous cases in {out}",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    run(args.root)
