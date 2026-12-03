"""Check tentative ring positions using the printed 15-degree grid in the real east view."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image


def main():
    photo, output = map(Path, sys.argv[1:])
    image = np.asarray(Image.open(photo).convert("L"), dtype=float)
    assert image.shape==(2352,1568) and photo.name=="IMG_3327.jpg"
    angles=np.arange(-45,46,15)
    # Approximate integer-column seeds for the readable painted meridians near the upper face.
    seed=np.array([240,382,567,786,1008,1193,1338])
    sample_rows=(215,270,300,400,450,475,600,630)
    landmarks=[]
    for y in sample_rows:
        vals=[]
        for x in seed:
            l=max(x-37,0);r=x+38
            strip=np.median(image[y-12:y+13,l:r],axis=0)
            # Average 3 samples to reduce fine crack or digital noise.
            sm=np.convolve(strip,np.ones(3)/3,"valid")
            middle=int((sm+.16*np.abs(np.arange(1,len(strip)-1)-37)).argmin())+1
            vals.append(l+middle)
        landmarks.append(vals)
    landmarks=np.asarray(landmarks)
    # A vertical paint stripe projects to a line; fit only upper intact, nearly straight paint.
    lines=[]
    for j in range(len(seed)):
        x=np.array(sample_rows); z=landmarks[:,j]
        best=None
        for k in range(len(x)):
            for h in range(k+1,len(x)):
                m=(z[h]-z[k])/(x[h]-x[k]);c=z[k]-m*x[k]
                ok=np.abs(z-(x*m+c))<=2.5
                score=(int(ok.sum()),-abs(m))
                if best is None or score>best[0]: best=(score,ok)
        lines.append(np.polyfit(x[best[1]],z[best[1]],1))
    lines=np.asarray(lines).T
    residual=landmarks-np.array([lines[0]*y+lines[1] for y in sample_rows])
    radians=np.radians(angles)
    # A scanline through parallel cylinder meridians obeys a planar projective map.
    output_rows=[]
    for y in (1300,1500,1670,1840):
        u=lines[0]*y+lines[1]
        norm=(u-780.)/700.
        X,Y=np.cos(radians),np.sin(radians)
        mat=np.stack((np.ones(len(X)),X,Y,-norm*X,-norm*Y),axis=1)
        a,b,c,d,e=np.linalg.lstsq(mat,norm,rcond=None)[0]
        def project(deg,r):
            theta=np.radians(deg);xx=r*np.cos(theta);yy=r*np.sin(theta)
            return 780.+700.*(a+b*xx+c*yy)/(1+d*xx+e*yy)
        # ±r sensitivity spans a near-design undeformed surface placement.
        # This does not constrain an already separated tip, so spot-check undamaged
        # shaft edges, left-right ordering, and the shape landmarks in the photographs.
        predicted={}
        local_checks={}
        # The unclamped solution extrapolates a central axis from a short arc.
        # Report a second family with the axis up to 75 px either side of the
        # observed east meridian. Use both as sensitivity checks, not as camera calibration.
        alternatives=[]
        for assumed_axis in np.linspace(u[3]-75,u[3]+75,31):
            vals=(u-assumed_axis)/700.
            mtx=np.stack((X,Y,-vals*X,-vals*Y),axis=1)
            aa,bb,dd,ee=np.linalg.lstsq(mtx,vals,rcond=None)[0]
            def proj(xx,yy):
                return assumed_axis+700*(aa*xx+bb*yy)/(1+dd*xx+ee*yy)
            err=float(np.mean((proj(X,Y)-u)**2)**.5)
            if err>8 or np.hypot(dd,ee)>.8:continue
            alt={}
            for angle in (-50,-30,-10,10,30,50):
                t=np.radians(angle)
                alt[angle]=[proj(s*np.cos(t),s*np.sin(t)) for s in (.84,.861,.88)]
            alternatives.append(alt)
        for angle in (-50,-30,-10,10,30,50):
            vals=[project(angle,r) for r in (.84,.861,.88)]
            predicted[str(angle)]=[round(min(vals),1),round(max(vals),1)]
            sens=[k for alt in alternatives for k in alt[angle]]
            local_checks[str(angle)]=[round(min(sens),1),round(max(sens),1)] if sens else None
        output_rows.append(dict(y=y,extrapolated_surface_grid_px=np.round(u,1).tolist(),
                                original_grid_rms_px=float(np.mean((project(angles,1.)-u)**2)**.5),
                                nominal_axis_position_px=predicted,alternative_fits=len(alternatives),
                                constrained_axis_position_px=local_checks))
    doc=dict(image=photo.name,dimensions=[1568,2352],angle_degrees=angles.tolist(),
             pairs_observed_on_upper_cover=landmarks.tolist(),sample_rows=sample_rows,
             vertical_fit_rms_px=float(np.mean(residual**2)**.5),
             projection_note="diagnostic, not an independently calibrated camera; deformed fragments can shift",
             reference_bar_radius_ratio=(610-51-15.9-35.8/2)/610,scans=output_rows)
    output.write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":
    main()
