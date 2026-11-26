"""Export exact source/target poses from continuous nuScenes demo runs."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import make_smoothing_spline

CASES = {'urban_flyover': 'long-nuscenes-urban-flyover-cut',
         'green_boulevard': 'long-nuscenes-green-boulevard',
         'city_frontage': 'long-nuscenes-city-frontage',
         'civic_avenue': 'long-nuscenes-civic-avenue',
         'office_avenue': 'long-nuscenes-office-avenue'}


def export(root, destination):
    routes={}
    for name,example in CASES.items():
        example += '-native'
        out=root/name
        settings=json.loads((out/'settings.json').read_text())
        info=json.loads((out/'input/provenance.json').read_text())
        time=np.asarray(info['timestamps_s'])
        with np.load(out/'cameras.npz') as d:
            source=d['cam_c2w_src_world'].astype(float)
            target=d['cam_c2w_world'].astype(float)
        with np.load(out/'cache/cameras.npz') as d:
            assert str(d['units'])=='meters'
            anchor=d['cam_c2w_world'][0].astype(float)
        source=anchor@source;target=anchor@target
        forward=source[0,:3,2].copy();forward[2]=0;forward/=np.linalg.norm(forward)
        up=np.array([0.,0.,1.]);basis=np.stack([np.cross(forward,up),up,forward])
        origin=source[0,:3,3]
        def samples(poses):
            return np.round(np.concatenate([(poses[:,:3,3]-origin)@basis.T,
                poses[:,:3,2]@basis.T],axis=1),5).tolist()
        routes[example]=dict(seconds=info['duration_s'],fps=settings['fps'],timestamps=time.tolist(),
            length=round(float(np.linalg.norm(np.diff(source[:,:3,3],axis=0),axis=1).sum()),3),
            poses=dict(source=samples(source),ours=samples(target)))
        if True:
            # Retain exact input poses; smooth only the displayed source frustum.
            display=source.copy()
            for axis in range(3):
                display[:,axis,3]=make_smoothing_spline(time,source[:,axis,3],lam=.1)(time)
                display[:,axis,2]=make_smoothing_spline(time,source[:,axis,2],lam=.1)(time)
            display[:,:3,2]/=np.linalg.norm(display[:,:3,2],axis=1)[:,None]
            routes[example]['displayPoses']={'source':samples(display)}
            routes[example]['displaySmoothing']={'method':'cubic smoothing spline','lambda':.1,'sourcePositionMaxDeviationM':float(np.linalg.norm(display[:,:3,3]-source[:,:3,3],axis=1).max()),'exactPosesRetained':True}
            routes[example]['smoothInterpolation']=True
    destination.write_text('// Generated from the metric cameras used for the nuScenes long-horizon renders.\n'
        '// Samples: [x, y, z, forwardX, forwardY, forwardZ]; each route stores actual per-frame sensor timestamps.\n'
        'window.nuscenesLongDrivingPoses = '+json.dumps(routes,separators=(',',':'))+';\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'assets/driving-nuscenes-long-poses.js')
    args=parser.parse_args();export(args.run_root,args.output)
