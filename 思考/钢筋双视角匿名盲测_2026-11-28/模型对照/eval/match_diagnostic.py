"""Visualize recorded proposals after unblinding, without re-running inference."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

out=Path(__file__).resolve().parent
exp=out.parent
fixture=exp.parent/'blind_pair_nov28_v1'/'reframed'
get=lambda p:json.loads(p.read_text())
score=get(out/'score.json')
paper='#faf9f4';ink='#243c3c';blue='#33bdff';green='#25e094';orange='#ffa02b'
cw,ch,margin,gap,head,foot=840,672,16,16,91,95
page=Image.new('RGB',(2*cw+2*margin+gap,ch+head+foot),paper)
p=ImageDraw.Draw(page)
fp=next(f for f in (out/'matching_legend_font.ttf',out/'matching_legend_font') if f.is_file())
cn=lambda sz:ImageFont.truetype(str(fp),sz)
en=lambda sz:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',sz)
report={'units':'native side-image pixels, x right, y down',
        'note':'SIFT proposals rejected by pipeline. No final side point or shape was submitted in either case.',
        'cases':{}}
for i,c in enumerate(('K','M')):
    diag=get(exp/'yolo'/c/'diagnostics.json')
    saved=score['cases'][c]['scores']['yolo']
    assert saved['reader_point_px'] is None and saved['shape_answer']=='unresolved'
    assert diag['assigned'] is None and diag['submission']['point'] is None
    ref=score['cases'][c]['geometric_p_px']
    proposed=diag['sift']['proposed_point']
    assert proposed and all(math.isfinite(a) for a in proposed)
    image=Image.open(fixture/'public'/c/'side.png').convert('RGB')
    masks=np.load(exp/'yolo'/c/'masks.npz')['masks']
    assert masks.shape==(len(diag['boxes']),image.height,image.width)
    for raw in masks:
        mask=Image.fromarray((raw.astype(bool)*255).astype('uint8'))
        edges=np.array(mask)!=np.array(mask.filter(ImageFilter.MinFilter(5)))
        broad=Image.fromarray((edges*255).astype('uint8')).filter(ImageFilter.MaxFilter(3))
        core=Image.fromarray((edges*255).astype('uint8'))
        image.paste('#074163',mask=broad)
        image.paste(blue,mask=core)
    d=ImageDraw.Draw(image)
    for point,is_diamond,clr in [(ref,False,green),(proposed,True,orange)]:
        x,y=point; radius=11
        for stroke,color in [(6,'#243439'),(3,clr)]:
            if is_diamond:
                d.line([(x,y-radius),(x+radius,y),(x,y+radius),(x-radius,y),(x,y-radius)],
                       fill=color,width=stroke,joint='curve')
            else:
                d.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=stroke)
    dist=math.dist(ref,proposed)
    report['cases'][c]={'source':'yolo/'+c+'/diagnostics.json: sift.proposed_point',
                        'proposed_px':proposed,'truth_px':ref,'proposal_error_px':dist,
                        'yolo_mask_count':len(masks),'final_point':saved['reader_point_px'],
                        'final_shape':saved['shape_answer']}
    xx=margin+i*(cw+gap)
    p.text((xx,23),'Case '+c,font=en(33),fill=ink)
    p.text((xx+150,24),'未定',font=cn(33),fill=ink)
    p.text((xx+262,33),f'Provisional error {dist:.1f} px',font=en(24),fill=ink)
    page.paste(image,(xx,head))

y=head+ch+13
p.line([(margin,y+13),(margin+30,y+13)],fill=blue,width=4)
p.text((margin+39,y),'YOLO',font=en(23),fill=ink)
p.text((margin+106,y),'候选轮廓',font=cn(23),fill=ink)
p.ellipse((margin+233,y+1,margin+257,y+25),outline=green,width=4)
p.text((margin+270,y),'几何真值',font=cn(23),fill=ink)
p.text((margin+371,y),'P',font=en(23),fill=ink)
x=margin+425
p.line([(x,y+12),(x+12,y),(x+24,y+12),(x+12,y+24),(x,y+12)],fill=orange,width=4)
p.text((x+35,y),'SIFT',font=en(23),fill=ink)
p.text((x+95,y),'橙色是已拒绝的提案，不是最终提交。',font=cn(23),fill=ink)
p.text((margin,y+40),'Both cases: no final target point or shape decision.',font=en(19),fill=ink)
page.save(out/'matching_diagnostic.jpg',quality=95,subsampling=0)
(out/'proposal_errors.json').write_text(json.dumps(report,indent=2)+'\n')
print([(c,round(v['proposal_error_px'],3)) for c,v in report['cases'].items()])
